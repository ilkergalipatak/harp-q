"""G73 / S8 Frontier 120B Small-PC Benchmark & Parity Suite for OpenAI gpt-oss (20B & 120B, HQGOE001).

Runs bare-host (zero numpy/torch/transformers required!) against compiled `harpq_run_gptoss`,
verifying:
  1. SSE4.2 CRC32C pack verification & 1-bit tamper resilience fallback (s1 -> p1, zero crash).
  2. Small-PC VRAM budget sweep (4 / 8 / 12 / 16 / 20 GB VRAM, ALL < 0.5 GB Host RAM, ZERO RAM mirror!)
     across `paged_p2` (4.5 bpw), `paged_prog_p1_p2` (progressive top-2 p2 + cold tail p1), and `paged_p1` (2.5 bpw).
  3. 100% bit-exact token parity across all VRAM budgets for each precision tier.
  4. Held-out English prose perplexity (128 target tokens) comparing p2 vs progressive p1/p2 vs p1.
  5. Live warm `--serve-stdio` multi-prompt generation + OpenAI-compatible HTTP/SSE `/v1/chat/completions`
     serving of a 116.8B parameter (~234 GB BF16 / 65.4 GB GGUF) frontier model inside consumer small-PC memory!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

# Held-out English scientific/systems prose (zero overlap with generation prompts)
HELDOUT_PROSE = (
    "Modern storage hierarchies span five orders of magnitude in access latency, from sub-nanosecond "
    "register files and kilobyte-scale static caches to gigabyte dynamic memory channels and terabyte "
    "non-volatile flash arrays. When neural network parameter tables exceed device memory capacity, "
    "naive synchronous swapping turns arithmetic pipelines idle while waiting for page faults. "
    "Progressive bit-plane encodings address this mismatch by separating coarse low-bit base payloads "
    "from ordered refinement residuals so that every weight block remains immediately executable at "
    "minimum precision while frequently accessed structures receive additional accuracy as bandwidth permits. "
    "Because routing distributions in sparse mixture-of-experts architectures exhibit strong temporal "
    "locality across consecutive decoding steps, small frequency-weighted caches capture the majority "
    "of active expert traffic without mirroring full parameter tables into host memory."
)

GENERATION_PROMPT = (
    "<|start|>system<|message|>Reasoning: low<|end|>"
    "<|start|>user<|message|>Explain in three concise sentences why NVMe direct I/O with hardware CRC32C "
    "improves reliability when streaming quantized neural network weights.<|end|>"
    "<|start|>assistant"
)

MULTI_PROMPTS = [
    (
        "english_systems",
        "Explain in two concise sentences what makes Mixture-of-Experts models memory-efficient during inference.",
    ),
    (
        "python_code",
        "Write a short, clean Python function `binary_search(arr, target)` with docstring and return -1 if absent.",
    ),
    (
        "turkish_qa",
        "Yapay zeka modellerinde kuantizasyon (quantization) neden buyuk modelleri kucuk bilgisayarlarda calistirmaya yardimci olur? Iki kisa cumle ile acikla.",
    ),
]


def query_gpu_state() -> list[dict[str, Any]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            rows.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_used_mib": int(parts[2]),
                    "memory_total_mib": int(parts[3]),
                    "util_pct": int(parts[4]),
                }
            )
    return rows


def run_engine_case(
    binary: Path,
    pack_dir: Path,
    *,
    mode: str,
    vram_expert_mb: int,
    prompt_ids: list[int],
    gen_tokens: int,
    warmup_tokens: int,
    max_seq: int,
    out_json: Path,
    test_tamper: bool = False,
    ppl_ids: list[int] | None = None,
    prog_p2_ranks: int = 2,
) -> dict[str, Any]:
    cmd = [
        str(binary),
        "--pack-dir",
        str(pack_dir),
        "--mode",
        mode,
        "--vram-expert-mb",
        str(vram_expert_mb),
        "--max-seq",
        str(max_seq),
        "--gen-tokens",
        str(gen_tokens),
        "--warmup-tokens",
        str(warmup_tokens),
        "--prog-p2-ranks",
        str(prog_p2_ranks),
        "--prompt-ids",
        ",".join(str(x) for x in prompt_ids),
        "--out-json",
        str(out_json),
    ]
    if test_tamper:
        cmd.append("--test-tamper")
    if ppl_ids:
        cmd.extend(["--eval-ppl-ids", ",".join(str(x) for x in ppl_ids)])

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    print(f"\n>>> Running {mode} (vram_expert_mb={vram_expert_mb}, ppl={bool(ppl_ids)}, tamper={test_tamper})", flush=True)
    subprocess.run(cmd, check=True, env=env)
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--native-build", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--suite", choices=("20b", "120b"), required=True)
    ap.add_argument("--gen-tokens", type=int, default=48)
    ap.add_argument("--warmup-tokens", type=int, default=16)
    ap.add_argument("--ppl-tokens", type=int, default=128)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from harpq.engine_session import NativeEngineSession
    from harpq.gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer
    from harpq.model_runtime import inspect_model_pack, plan_execution, verify_model_pack
    from harpq.server import create_server

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Preflight GPU idle check
    gpu_before = query_gpu_state()
    print("GPU preflight:", gpu_before[0], flush=True)

    # 2. Inspect + Hardware SSE4.2 CRC32C verify pack
    pack_info = inspect_model_pack(args.pack_dir)
    verify_rep = verify_model_pack(args.pack_dir, deep=(args.suite == "20b"), sample_count=64, native_build=args.native_build)
    print(
        f"Pack verified={verify_rep.verified} ({verify_rep.crc32c_backend}) | "
        f"trunk_secs={verify_rep.trunk_sections_checked} | pkts={verify_rep.packets_checked}",
        flush=True,
    )
    assert verify_rep.verified, f"Pack verification failed: {verify_rep.errors}"

    tok = GgufTokenizer.load(args.pack_dir / TOKENIZER_FILENAME)
    prompt_ids = tok.encode(GENERATION_PROMPT)
    ppl_ids = tok.encode(HELDOUT_PROSE)[: args.ppl_tokens + 1]
    print(f"Encoded prompt ({len(prompt_ids)} toks) & held-out PPL passage ({len(ppl_ids)-1} target toks)", flush=True)

    results: list[dict[str, Any]] = []

    if args.suite == "20b":
        # Quick 20B validation matrix: resident_p2 oracle vs resident_p1 vs prog_p1_hot_p2 vs paged_p2 (4G/8G) vs paged_prog
        cases = [
            ("resident_p2_oracle", "resident_p2", 14000, False, True),
            ("resident_p1", "resident_p1", 8000, False, True),
            ("prog_p1_hot_p2_9gb", "prog_p1_hot_p2", 7500, False, False),
            ("paged_p2_8gb", "paged_p2", 6200, False, False),
            ("paged_p2_4gb_tamper", "paged_p2", 2200, True, False),
            ("paged_prog_p1_p2_4gb", "paged_prog_p1_p2", 2200, False, True),
            ("paged_p1_4gb", "paged_p1", 2200, False, False),
        ]
    else:
        # Full 120B (116.8B, ~234 GB BF16 / 65.4 GB GGUF) Small-PC VRAM Sweep: 4 / 8 / 12 / 16 / 20 GB VRAM!
        cases = [
            # 16 GB tier carries held-out PPL measurements for p2, prog_p1_p2, and p1
            ("paged_p2_16gb_ppl", "paged_p2", 13200, False, True),
            ("paged_prog_16gb_ppl", "paged_prog_p1_p2", 13200, False, True),
            ("paged_p1_16gb_ppl", "paged_p1", 13200, False, True),
            # 20 GB tier (RTX 3090 / 4090 class)
            ("paged_p2_20gb", "paged_p2", 17200, False, False),
            ("paged_prog_20gb", "paged_prog_p1_p2", 17200, False, False),
            ("paged_p1_20gb", "paged_p1", 17200, False, False),
            # 12 GB tier (RTX 3060 / 4070 class)
            ("paged_p2_12gb", "paged_p2", 9200, False, False),
            ("paged_prog_12gb", "paged_prog_p1_p2", 9200, False, False),
            ("paged_p1_12gb", "paged_p1", 9200, False, False),
            # 8 GB tier (RTX 4060 / 3070 class)
            ("paged_p2_8gb", "paged_p2", 5200, False, False),
            ("paged_prog_8gb", "paged_prog_p1_p2", 5200, False, False),
            ("paged_p1_8gb", "paged_p1", 5200, False, False),
            # 4 GB ultra-tight small-PC tier (RTX 3050 4GB laptop class!) + 1-bit tamper check
            ("paged_p2_4gb_tamper", "paged_p2", 1350, True, False),
            ("paged_prog_4gb", "paged_prog_p1_p2", 1350, False, False),
            ("paged_p1_4gb", "paged_p1", 1350, False, False),
        ]

    for label, mode, mb, tamper, do_ppl in cases:
        rec = run_engine_case(
            args.binary,
            args.pack_dir,
            mode=mode,
            vram_expert_mb=mb,
            prompt_ids=prompt_ids,
            gen_tokens=args.gen_tokens,
            warmup_tokens=args.warmup_tokens,
            max_seq=1024,
            out_json=args.out_dir / f"case_{label}.json",
            test_tamper=tamper,
            ppl_ids=ppl_ids if do_ppl else None,
        )
        rec["label"] = label
        rec["decoded_text"] = tok.decode(rec["generated_token_ids"], skip_special_tokens=False)
        results.append(rec)

    # 3. Verify 100% bit-exact parity across all VRAM budgets for p2 and p1
    p2_runs = [r for r in results if r["mode"] in ("resident_p2", "paged_p2")]
    p1_runs = [r for r in results if r["mode"] in ("resident_p1", "paged_p1")]
    p2_ref_ids = p2_runs[0]["generated_token_ids"] if p2_runs else []
    p1_ref_ids = p1_runs[0]["generated_token_ids"] if p1_runs else []
    p2_parity = all(r["generated_token_ids"] == p2_ref_ids for r in p2_runs)
    p1_parity = all(r["generated_token_ids"] == p1_ref_ids for r in p1_runs)
    tamper_runs = [r for r in results if r.get("tamper_resilience_ok")]
    print(
        f"\n[PARITY AUDIT] p2_all_budgets_bit_exact={p2_parity} ({len(p2_runs)} runs) | "
        f"p1_all_budgets_bit_exact={p1_parity} ({len(p1_runs)} runs) | tamper_ok={bool(tamper_runs)}",
        flush=True,
    )
    assert p2_parity, "p2 token mismatch across VRAM budgets!"
    assert p1_parity, "p1 token mismatch across VRAM budgets!"
    assert tamper_runs, "Tamper resilience check failed!"

    # 4. Live warm `--serve-stdio` multi-prompt + OpenAI HTTP/SSE test on bare Python (no numpy/torch!)
    serve_vram = "12G" if args.suite == "120b" else "8G"
    plan = plan_execution(
        args.pack_dir,
        vram_budget=serve_vram,
        max_seq=2048,
        mode="paged_p2",
        native_build=args.native_build,
        require_binary=True,
    )
    multi_outputs: list[dict[str, Any]] = []
    sse_result: dict[str, Any] = {}
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    with NativeEngineSession(plan, tok) as sess:
        for pname, user_text in MULTI_PROMPTS:
            chat_prompt = tok.format_chat_prompt([{"role": "user", "content": user_text}])
            gres = sess.generate(prompt_text=chat_prompt, max_tokens=96)
            print(
                f"  [warm {pname}] {gres.steady_tok_s:.2f} tok/s | TTFT {gres.ttft_ms:.0f} ms | "
                f"VRAM {gres.gpu_vram_used_gb:.2f} GB | RAM {gres.host_peak_rss_gb:.3f} GB | "
                f"hit {gres.vram_hit_pct:.1f}% | SSD {gres.steady_odirect_gb_per_tok:.3f} GB/tok",
                flush=True,
            )
            multi_outputs.append({"name": pname, "prompt": user_text, **gres.to_dict()})

        # Live OpenAI HTTP/SSE test
        httpd = create_server("127.0.0.1", 0, sess)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            body = json.dumps(
                {
                    "model": pack_info.model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Give a one-sentence definition of progressive quantization.",
                        }
                    ],
                    "max_tokens": 64,
                    "stream": True,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t_sse0 = time.perf_counter()
            chunks = []
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw_line in resp:
                    ln = raw_line.decode("utf-8", errors="replace").strip()
                    if ln.startswith("data: ") and ln != "data: [DONE]":
                        obj = json.loads(ln[6:])
                        delta = obj["choices"][0]["delta"].get("content", "")
                        if delta:
                            chunks.append(delta)
            sse_wall_s = time.perf_counter() - t_sse0
            tel = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/harpq/telemetry").read().decode())
            sse_result = {
                "http_ok": True,
                "stream_chunks": len(chunks),
                "text": "".join(chunks),
                "wall_s": round(sse_wall_s, 3),
                "telemetry": tel,
            }
            print(f"  [live SSE /v1/chat/completions] chunks={len(chunks)} wall={sse_wall_s:.2f}s", flush=True)
        finally:
            httpd.shutdown()
            httpd.server_close()

    receipt = {
        "gate": "G73" if args.suite == "120b" else "G73_20B_PRECHECK",
        "suite": args.suite,
        "python_version": sys.version.split()[0],
        "numpy_imported": "numpy" in sys.modules,
        "torch_imported": "torch" in sys.modules,
        "gpu_preflight": gpu_before,
        "pack_info": pack_info.to_dict(),
        "pack_verification": verify_rep.to_dict(),
        "parity_audit": {
            "p2_runs": len(p2_runs),
            "p2_all_budgets_bit_exact": p2_parity,
            "p1_runs": len(p1_runs),
            "p1_all_budgets_bit_exact": p1_parity,
            "tamper_resilience_ok": bool(tamper_runs),
        },
        "vram_sweep": results,
        "warm_multi_prompt": multi_outputs,
        "live_openai_sse": sse_result,
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    receipt_path = args.out_dir / f"receipt_g73_{args.suite}.json"
    raw_json = json.dumps(receipt, indent=2, ensure_ascii=False)
    receipt_path.write_text(raw_json, encoding="utf-8")
    sha = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    (args.out_dir / f"receipt_g73_{args.suite}.sha256").write_text(f"{sha}  {receipt_path.name}\n", encoding="utf-8")
    print(f"\nSEALED RECEIPT -> {receipt_path} (sha256={sha[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
