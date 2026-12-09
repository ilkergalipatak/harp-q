"""G67: Pure C++17/CUDA Standalone Runtime (harpq_run) vs llama.cpp on Exclusive RTX 4090 GPU 0.

1. Exports HQSH0001 shared_f16.bin (embed_tokens, 65 RMSNorm weights, RHT signs, p3 lm_head) with SSE4.2 CRC32C.
2. Captures PyTorch reference greedy tokens (d=16, 32 tokens) for p2, q4tier, p3 in an isolated subprocess so
   PyTorch releases 100% of VRAM before native benchmarking!
3. Verifies GPU 0 is exclusive 0 MiB, then executes standalone C++17/CUDA binary /work/build/harpq_run
   (ZERO Python, ZERO PyTorch, ZERO cuBLAS):
     - Cold multi-threaded O_DIRECT + SSE4.2 CRC32C boot + Peak RSS (VmHWM)
     - Native Ada sm_89 Tensor Core WMMA pp=512 prefill across all 5 progressive operating points
     - Native self-stepping cudaGraphExec_t decode across d = 16, 256, 512, 1024, 2048
4. Verifies greedy token parity between pure C++ harpq_run and PyTorch reference!
5. Benchmarks llama.cpp (-sm none -mg 0 -fa 1) on the EXACT same 5 depths + pp=512 in the same exclusive session!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from run_g60_exclusive_abba import query_gpu_telemetry


def run_llama_suite(llama_bench: Path, lib_dir: Path, gguf: Path) -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    def invoke(args: list[str]) -> dict:
        cmd = [
            str(llama_bench), "-m", str(gguf), "-ngl", "99", "-sm", "none", "-mg", "0",
            "-ctk", "f16", "-ctv", "f16", "-mmp", "1", "-r", "5", "-o", "json", "-fa", "1",
            *args,
        ]
        rec = json.loads(subprocess.check_output(cmd, env=env, text=True, stderr=subprocess.DEVNULL))[0]
        med = float(np.median(rec["samples_ts"])) if rec.get("samples_ts") else float(rec["avg_ts"])
        return {
            "median_ts": round(med, 2),
            "avg_ts": round(float(rec["avg_ts"]), 2),
            "ms_per_unit": round(1000.0 / med, 3),
        }

    out = {"pp512": invoke(["-p", "512", "-n", "0"]), "decode_depths": {}}
    for depth in (16, 256, 512, 1024, 2048):
        tg = 128 if depth == 16 else 64
        out["decode_depths"][str(depth)] = invoke(["-p", "0", "-n", str(tg), "-d", str(depth)])
        print(f"  [llama.cpp FA1 d={depth:4d} tg={tg:3d}] median={out['decode_depths'][str(depth)]['median_ts']:6.2f} tok/s", flush=True)
    return out


def capture_pytorch_parity_tokens(a: argparse.Namespace) -> dict:
    """Capture exact 32-token greedy outputs from PyTorch MistralWmmaAndSpecGraphEngine for parity audit."""
    import torch as t
    from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
    from harpq.symmetric_pack import SymmetricPackReader, register_native_crc32c_lib
    from run_g50_mistral_live_cuda import GpuPackedMatrix, pack_sym_nest_rht_gpu
    from run_g64_tensorcore_prefill_and_speculative import MistralWmmaAndSpecGraphEngine, SymFusedF16CudaLib
    from score_down_swap_probe import GgufBank
    from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton

    device = t.device("cuda:0")
    assert register_native_crc32c_lib(a.so_path)
    f16_lib = SymFusedF16CudaLib(a.so_path)
    bank = GgufBank(a.gguf, a.lib, device)
    signs_by_dim = {dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device) for dim in (4096, 14336)}

    class Dummy:
        def linear(self, n, x, _p=None):
            raise NotImplementedError

    net, _st, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")}, Dummy()
    )
    for n in sorted(shared):
        pp, k = n.rsplit(".", 1)
        setattr(net.get_submodule(pp), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)

    reader = SymmetricPackReader(a.pack_dir, use_odirect=True)
    q6k_tier = set(reader.manifest["metadata"]["q6k_tier_matrices"])
    equal_attn_p3 = {n for n in order if ".self_attn." in n} | q6k_tier
    packed_map = {}
    for n in order:
        rec0 = reader.records[(n, 0)]
        r0, r1, r2 = reader.load_stage(n, 0), reader.load_stage(n, 1), reader.load_stage(n, 2)
        codes = [t.from_numpy(np.frombuffer(r.stage.packed_codes, dtype=np.uint8).reshape(rec0.orig_rows, rec0.orig_cols // 4).copy()).to(device) for r in (r0, r1, r2)]
        s0 = t.from_numpy(np.ascontiguousarray(r0.stage.scales, dtype="<f2").view(np.uint16).reshape(-1).copy()).to(device)
        packed_map[n] = GpuPackedMatrix(rec0.orig_rows, rec0.orig_cols, codes, s0, is_q6k_tier=(n in q6k_tier))
    lm_head_pm = pack_sym_nest_rht_gpu(net.lm_head.weight.detach().float(), signs_by_dim[4096], stage_count=3, is_q6k_tier=True)

    eng = MistralWmmaAndSpecGraphEngine(net, cfg, f16_lib, packed_map, signs_by_dim, equal_attn_p3, lm_head_pm, device)
    eng.capture([("p2", 1), ("q4tier", 1), ("p3", 1)])
    base_prompt = [1, 560, 6267, 10687, 28725, 5584, 24041, 349, 2598, 272, 6258, 4399, 2948, 2889, 354, 4170]
    out = {}
    for m in ("p2", "q4tier", "p3"):
        toks, _ = eng.generate_standalone(base_prompt, 32, m)
        out[m] = toks
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--harpq-run", type=Path, required=True)
    p.add_argument("--llama-bench", type=Path, required=True)
    p.add_argument("--llama-lib-dir", type=Path, required=True)
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--pack-dir", type=Path, required=True)
    p.add_argument("--shared-bin", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--worker", choices=("main", "pytorch_ref"), default="main")
    p.add_argument("--worker-out", type=Path, default=None)
    a = p.parse_args()

    if a.worker == "pytorch_ref":
        assert a.worker_out is not None
        res = capture_pytorch_parity_tokens(a)
        a.worker_out.write_text(json.dumps(res))
        return

    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    tel_start = query_gpu_telemetry(a.gpu_uuid)
    assert tel_start["exclusive_idle"], f"GPU not idle: {tel_start}"

    # 1. Capture PyTorch reference greedy tokens in isolated subprocess (releases 100% VRAM!)
    ref_path = a.out / "tmp_g67_pt_ref.json"
    subprocess.run(
        [sys.executable, __file__, *sys.argv[1:], "--worker", "pytorch_ref", "--worker-out", str(ref_path)],
        check=True,
    )
    pt_ref = json.loads(ref_path.read_text())
    ref_path.unlink(missing_ok=True)
    time.sleep(1.5)

    # 2. Run pure C++17/CUDA harpq_run on verified exclusive 0 MiB GPU 0!
    tel_pre_cpp = query_gpu_telemetry(a.gpu_uuid)
    assert tel_pre_cpp["exclusive_idle"], f"GPU not idle before harpq_run: {tel_pre_cpp}"
    cpp_json = a.out / "harpq_run_raw.json"
    subprocess.run(
        [
            str(a.harpq_run),
            "--pack-dir", str(a.pack_dir),
            "--shared", str(a.shared_bin),
            "--out", str(cpp_json),
            "--io-threads", "4",
        ],
        check=True,
    )
    cpp_res = json.loads(cpp_json.read_text())
    time.sleep(1.5)

    # Verify exact greedy token parity between pure C++ harpq_run and PyTorch reference!
    parity = {}
    for m in ("p2", "q4tier", "p3"):
        c_toks = cpp_res["parity_tokens_d16"][m]
        p_toks = pt_ref[m]
        n_match = sum(1 for x, y in zip(c_toks, p_toks) if x == y)
        prefix_match = 0
        for x, y in zip(c_toks, p_toks):
            if x == y:
                prefix_match += 1
            else:
                break
        parity[m] = {
            "total_tokens": len(p_toks),
            "exact_token_matches": n_match,
            "contiguous_prefix_match": prefix_match,
            "cpp_tokens_first16": c_toks[:16],
            "pytorch_tokens_first16": p_toks[:16],
        }
        print(f"  [G67 Parity {m:6s}] exact={n_match}/{len(p_toks)} contiguous_prefix={prefix_match}/{len(p_toks)}", flush=True)

    # 3. Same-session exclusive llama.cpp FA1 control across all 5 depths + pp=512!
    tel_pre_llama = query_gpu_telemetry(a.gpu_uuid)
    assert tel_pre_llama["exclusive_idle"], f"GPU not idle before llama.cpp: {tel_pre_llama}"
    llama_res = run_llama_suite(a.llama_bench, a.llama_lib_dir, a.gguf)
    tel_end = query_gpu_telemetry(a.gpu_uuid)

    # Build clean side-by-side comparison table!
    comparison = {}
    for rec in cpp_res["decode_scaling"]:
        d_key = str(rec["depth"])
        m_key = rec["mode"]
        ll_ts = llama_res["decode_depths"][d_key]["median_ts"]
        comparison.setdefault(d_key, {})[m_key] = {
            "harpq_cpp_ts": rec["median_ts"],
            "llama_cpp_fa1_ts": ll_ts,
            "vs_llamacpp_pct": round(100.0 * (rec["median_ts"] - ll_ts) / ll_ts, 2),
        }

    receipt = {
        "experiment": "G67_pure_cpp17_cuda_standalone_harpq_run_vs_llamacpp",
        "gpu_uuid": a.gpu_uuid,
        "telemetry_pre_cpp": tel_pre_cpp,
        "telemetry_pre_llama": tel_pre_llama,
        "telemetry_end": tel_end,
        "harpq_run_cpp": cpp_res,
        "pytorch_vs_cpp_greedy_parity": parity,
        "llama_cpp_fa1_control": llama_res,
        "head_to_head_decode": comparison,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (a.out / "receipt_g67.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    print(f"\nG67 PURE C++17/CUDA BENCHMARK COMPLETE in {receipt['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
