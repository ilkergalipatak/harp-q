"""G59-G60: Official Exclusive-GPU ABBA Benchmark — llama.cpp Q4_K_M CUDA vs HARP-Q FP16 Fused CUDA Graph.

Runs strictly on an exclusively idle physical RTX 4090 (verified via host nvidia-smi: memory.used <= 768 MiB,
utilization.gpu == 0%, zero other compute processes BEFORE and AFTER every ABBA round):
  - G59: Official exclusive-GPU sm_89 symmetric GEMV + online RHT-128 microbenchmark (14,336 x 4,096, p1..p4).
  - G60: Interleaved A1 -> B1 -> B2 -> A2 head-to-head decode benchmark on identical Mistral-7B-v0.1:
      A = llama.cpp llama-bench (CUDA sm_89, Q4_K_M GGUF, -ngl 99, FP16 KV, BOTH -fa 0 and -fa 1)
          at matched (depth=16, tg=64), (depth=16, tg=128), plus standard (pp=512, tg=128).
      B = HARP-Q FP16 Fused QKV + GateUpSiLU Static-KV CUDA Graph (cold-booted from HQSP0001 via O_DIRECT)
          across p1, p2, q4tier, q4_equal_attn, p3, and dynamic_p2_q4t_p3 at matched (depth=16, tg=64 & tg=128),
          evaluated with BOTH FP16 lm_head and progressive p3 (6.125 bpw) lm_head (with G42 PPL check!).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch as t
import torch.nn.functional as F
from transformers import AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.integrity import sha256_file as digest
from harpq.symmetric_pack import SymmetricPackReader, register_native_crc32c_lib
from run_g50_mistral_live_cuda import GpuPackedMatrix, pack_sym_nest_rht_gpu
from run_g53_cudagraph_and_longctx import rotate_half
from run_g55_fp16_fused_cudagraph import Fp16FusedCudaGraphMistral, SymFusedF16CudaLib
from score_down_swap_probe import GgufBank
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton


def query_gpu_telemetry(gpu_uuid: str) -> dict:
    """Query live nvidia-smi telemetry and compute-app count for the target physical GPU UUID."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.gr,clocks.mem,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    row = None
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 10 and parts[1] == gpu_uuid:
            row = parts
            break
    assert row is not None, f"GPU UUID {gpu_uuid} not found in nvidia-smi"
    apps_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
        text=True,
    )
    active_apps = [
        l.strip() for l in apps_out.strip().splitlines()
        if l.strip() and l.strip().startswith(gpu_uuid)
    ]
    used_mib = int(float(row[3]))
    util_pct = int(float(row[5]))
    return {
        "index": int(row[0]),
        "uuid": row[1],
        "name": row[2],
        "memory_used_mib": used_mib,
        "memory_free_mib": int(float(row[4])),
        "utilization_gpu_pct": util_pct,
        "temperature_c": int(float(row[6])),
        "clock_gr_mhz": int(float(row[7])),
        "clock_mem_mhz": int(float(row[8])),
        "power_draw_w": float(row[9]),
        "other_compute_apps": active_apps,
        "exclusive_idle": (used_mib <= 768 and util_pct == 0 and len(active_apps) == 0),
    }


def run_llama_bench_round(llama_bench: Path, lib_dir: Path, gguf: Path, round_tag: str) -> dict:
    """Run llama.cpp llama-bench (CUDA sm_89, ngl=99, FP16 KV) for both -fa 0 and -fa 1."""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    results = {}
    cases = [
        ("tg64_d16_fa0", ["-p", "0", "-n", "64", "-d", "16", "-fa", "0"]),
        ("tg64_d16_fa1", ["-p", "0", "-n", "64", "-d", "16", "-fa", "1"]),
        ("tg128_d16_fa0", ["-p", "0", "-n", "128", "-d", "16", "-fa", "0"]),
        ("tg128_d16_fa1", ["-p", "0", "-n", "128", "-d", "16", "-fa", "1"]),
        ("pp512_fa1", ["-p", "512", "-n", "0", "-fa", "1"]),
    ]
    for name, extra in cases:
        cmd = [
            str(llama_bench),
            "-m", str(gguf),
            "-ngl", "99",
            "-ctk", "f16",
            "-ctv", "f16",
            "-mmp", "1",
            "-r", "5",
            "-o", "json",
            *extra,
        ]
        raw = subprocess.check_output(cmd, env=env, text=True, stderr=subprocess.DEVNULL)
        arr = json.loads(raw)
        assert len(arr) == 1
        rec = arr[0]
        results[name] = {
            "avg_ts": float(rec["avg_ts"]),
            "stddev_ts": float(rec["stddev_ts"]),
            "samples_ts": [float(x) for x in rec.get("samples_ts", [])],
            "median_ts": float(np.median(rec["samples_ts"])) if rec.get("samples_ts") else float(rec["avg_ts"]),
            "avg_ns": int(rec["avg_ns"]),
            "model_size_bytes": int(rec["model_size"]),
            "n_prompt": int(rec["n_prompt"]),
            "n_gen": int(rec["n_gen"]),
            "n_depth": int(rec["n_depth"]),
            "flash_attn": bool(rec["flash_attn"]),
        }
        print(
            f"  [llama.cpp {round_tag}] {name:14s}: median={results[name]['median_ts']:6.2f} tok/s "
            f"(avg={results[name]['avg_ts']:6.2f} ± {results[name]['stddev_ts']:.2f})",
            flush=True,
        )
    return results


class Fp16FusedWithQuantLmHead(Fp16FusedCudaGraphMistral):
    """Optional variant quantizing lm_head (32000 x 4096) at progressive p3 (6.125 bpw) to match llama.cpp Q6_K lm_head."""

    def __init__(self, *args, lm_head_pm: GpuPackedMatrix | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.lm_head_pm = lm_head_pm
        self.d_logits_f16 = t.empty((1, 32000), device=self.device, dtype=t.float16) if lm_head_pm is not None else None

    def _decode_step_ops(self, mode: str) -> None:
        if self.lm_head_pm is None:
            return super()._decode_step_ops(mode)
        h = F.embedding(self.d_tok, self.embed_w)
        cos = self.cos_table.index_select(0, self.d_pos).view(1, 1, 1, 128)
        sin = self.sin_table.index_select(0, self.d_pos).view(1, 1, 1, 128)
        mask = t.where(self.d_seq_arange <= self.d_pos.view(1, 1, 1, 1), self.d_zero, self.d_neginf)

        for i in range(self.n_layers):
            (nq, pm_q), (nk, pm_k), (nv, pm_v), (no, pm_o), (ng, pm_g), (nu, pm_u), (nd, pm_d) = self.layers[i]
            h_norm = self._rmsnorm_f16(h, self.in_norm_w[i], self.eps)
            self.lib.rht128_f16(h_norm, self.signs_4096, self.d_rot4096)
            self.lib.fused_qkv_f16(
                self.d_rot4096,
                pm_q, self._prefix(mode, nq, pm_q),
                pm_k, self._prefix(mode, nk, pm_k),
                pm_v, self._prefix(mode, nv, pm_v),
                self.d_q, self.d_k, self.d_v,
            )
            q = self.d_q.view(1, 32, 1, 128)
            k = self.d_k.view(1, 8, 1, 128)
            v = self.d_v.view(1, 8, 1, 128)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            self.k_cache[i].index_copy_(2, self.d_pos, k)
            self.v_cache[i].index_copy_(2, self.d_pos, v)
            scores = t.matmul(q.view(1, 8, 4, 128), self.k_cache[i].transpose(-1, -2)) * self.inv_sqrt_128
            probs = F.softmax(scores + mask, dim=-1, dtype=t.float32).to(t.float16)
            attn_out = t.matmul(probs, self.v_cache[i]).reshape(1, 4096).contiguous()
            self.lib.rht128_f16(attn_out, self.signs_4096, self.d_rot4096)
            self.lib.gemv_f16(self.d_rot4096, pm_o, self._prefix(mode, no, pm_o), self.d_o)
            h = h + self.d_o

            h_norm2 = self._rmsnorm_f16(h, self.post_norm_w[i], self.eps)
            self.lib.rht128_f16(h_norm2, self.signs_4096, self.d_rot4096)
            self.lib.fused_gate_up_silu_f16(
                self.d_rot4096,
                pm_g, self._prefix(mode, ng, pm_g),
                pm_u, self._prefix(mode, nu, pm_u),
                self.d_mlp_mid,
            )
            self.lib.rht128_f16(self.d_mlp_mid, self.signs_14336, self.d_rot14336)
            self.lib.gemv_f16(self.d_rot14336, pm_d, self._prefix(mode, nd, pm_d), self.d_down)
            h = h + self.d_down

        h_f = self._rmsnorm_f16(h, self.norm_w, self.eps)
        self.lib.rht128_f16(h_f, self.signs_4096, self.d_rot4096)
        self.lib.gemv_f16(self.d_rot4096, self.lm_head_pm, 3, self.d_logits_f16)
        self.d_next_tok.copy_(self.d_logits_f16.argmax(dim=-1))


def run_harpq_round(a: argparse.Namespace, round_tag: str, check_p3_lmhead_ppl: bool) -> dict:
    """Boot HARP-Q cold from HQSP0001 via O_DIRECT, capture CUDA Graphs, and time tg=64 & tg=128 at depth=16."""
    device = t.device("cuda:0")
    assert register_native_crc32c_lib(a.so_path)
    f16_lib = SymFusedF16CudaLib(a.so_path)
    bank = GgufBank(a.gguf, a.lib, device)
    tok = AutoTokenizer.from_pretrained(a.tok_dir, local_files_only=True, trust_remote_code=False)
    signs_by_dim = {
        dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device)
        for dim in (4096, 14336)
    }

    class Dummy:
        def linear(self, name, x, _p=None): raise NotImplementedError

    net, _st, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")},
        Dummy(),
    )
    for n in sorted(shared):
        p, k = n.rsplit(".", 1)
        setattr(net.get_submodule(p), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)
    net.eval()

    # Boot all 224 layers from HQSP0001 via real Linux O_DIRECT
    t_boot = time.perf_counter()
    reader = SymmetricPackReader(a.pack_dir, use_odirect=True)
    q6k_tier = set(reader.manifest["metadata"]["q6k_tier_matrices"])
    equal_attn_p3 = {n for n in order if ".self_attn." in n} | q6k_tier
    packed_map: dict[str, GpuPackedMatrix] = {}
    for n in order:
        rec0 = reader.records[(n, 0)]
        rows, cols = rec0.orig_rows, rec0.orig_cols
        r0 = reader.load_stage(n, 0)
        r1 = reader.load_stage(n, 1, expected_parent_sha256=r0.sha256)
        r2 = reader.load_stage(n, 2, expected_parent_sha256=r1.sha256)
        assert r0.used_odirect and r1.used_odirect and r2.used_odirect
        codes = [
            t.from_numpy(np.frombuffer(r.stage.packed_codes, dtype=np.uint8).reshape(rows, cols // 4).copy()).to(device, non_blocking=True)
            for r in (r0, r1, r2)
        ]
        s0_u16 = t.from_numpy(
            np.ascontiguousarray(r0.stage.scales, dtype="<f2").view(np.uint16).reshape(-1).copy()
        ).to(device, non_blocking=True)
        packed_map[n] = GpuPackedMatrix(rows, cols, codes, s0_u16, is_q6k_tier=(n in q6k_tier))
    t.cuda.synchronize()
    boot_s = round(time.perf_counter() - t_boot, 3)

    # Also build progressive p3 (6.125 bpw) lm_head for fair comparison vs llama.cpp's Q6_K lm_head!
    lm_head_pm = pack_sym_nest_rht_gpu(net.lm_head.weight.detach().float(), signs_by_dim[4096], stage_count=3, is_q6k_tier=True)

    # Exact 16-token prompt to match llama-bench -d 16!
    prompt = "In computer architecture, memory bandwidth is often the primary bottleneck for modern neural network inference and large language models"
    prompt_ids = tok.encode(prompt, add_special_tokens=True)[:16]
    assert len(prompt_ids) == 16

    out = {"odirect_boot_s": boot_s, "variants": {}}

    for vname, use_q_lm in (("fp16_lmhead", False), ("p3_lmhead", True)):
        runner = Fp16FusedWithQuantLmHead(
            net, cfg, f16_lib, packed_map, signs_by_dim, equal_attn_p3, device,
            max_seq=256, lm_head_pm=(lm_head_pm if use_q_lm else None),
        )
        if use_q_lm:
            # Drop FP16 lm_head reference inside runner to measure true lower VRAM
            runner.lm_head_w = t.empty((0,), device=device, dtype=t.float16)

        t.cuda.reset_peak_memory_stats(device)
        runner.capture_all(("p1", "p2", "q4tier", "q4_equal_attn", "p3"))

        v_res = {"peak_vram_gb": round(t.cuda.max_memory_allocated(device) / 1e9, 3), "tiers": {}}
        schedules = [
            ("p1", lambda _s: "p1"),
            ("p2", lambda _s: "p2"),
            ("q4tier", lambda _s: "q4tier"),
            ("q4_equal_attn", lambda _s: "q4_equal_attn"),
            ("p3", lambda _s: "p3"),
            ("dynamic_p2_q4t_p3", lambda s: "p2" if s < 16 else ("q4tier" if s < 32 else "p3")),
        ]
        for tname, sched in schedules:
            v_res["tiers"][tname] = {}
            for gen_len in (64, 128):
                # Warmup 2 runs + 5 timed repeats matching llama-bench -r 5
                for _ in range(2):
                    runner.generate(prompt_ids, gen_len, sched)
                samples_ts = []
                for _ in range(5):
                    _toks, dt = runner.generate(prompt_ids, gen_len, sched)
                    samples_ts.append(float((gen_len - 1) / dt))
                med = float(np.median(samples_ts))
                avg = float(np.mean(samples_ts))
                std = float(np.std(samples_ts))
                v_res["tiers"][tname][f"tg{gen_len}_d16"] = {
                    "median_ts": round(med, 2),
                    "avg_ts": round(avg, 2),
                    "stddev_ts": round(std, 2),
                    "samples_ts": [round(x, 2) for x in samples_ts],
                    "ms_per_tok": round(1000.0 / med, 3),
                }
                print(
                    f"  [HARP-Q {round_tag} {vname:11s}] {tname:17s} tg{gen_len:3d}_d16: "
                    f"median={med:6.2f} tok/s (avg={avg:6.2f} ± {std:.2f})",
                    flush=True,
                )

        # On first round, verify p3_lmhead PPL parity on G42 32-doc panel so quality is proven!
        if use_q_lm and check_p3_lmhead_ppl:
            panel_ids = np.load(a.g42_dir / "panel_ids.npy", allow_pickle=False)
            # Re-enable lm_head scoring via p3 lm_head
            seq = panel_ids.shape[1] - 1
            cos = runner.cos_table[:seq].view(1, 1, seq, 128)
            sin = runner.sin_table[:seq].view(1, 1, seq, 128)
            causal = t.triu(t.full((1, 1, seq, seq), -65000.0, device=device, dtype=t.float16), diagonal=1)
            rot4 = t.empty((seq, 4096), device=device, dtype=t.float16)
            rot14 = t.empty((seq, 14336), device=device, dtype=t.float16)
            qb = t.empty((seq, 4096), device=device, dtype=t.float16)
            kb = t.empty((seq, 1024), device=device, dtype=t.float16)
            vb = t.empty((seq, 1024), device=device, dtype=t.float16)
            ob = t.empty((seq, 4096), device=device, dtype=t.float16)
            mb = t.empty((seq, 14336), device=device, dtype=t.float16)
            db = t.empty((seq, 4096), device=device, dtype=t.float16)
            lb = t.empty((seq, 32000), device=device, dtype=t.float16)
            rows_nll = []
            with t.no_grad():
                for d_i in range(panel_ids.shape[0]):
                    inp = t.from_numpy(panel_ids[d_i, :-1].copy()).to(device)
                    lbl = t.from_numpy(panel_ids[d_i, 1:].copy()).to(device)
                    h = F.embedding(inp, runner.embed_w)
                    for i in range(runner.n_layers):
                        (nq, pm_q), (nk, pm_k), (nv, pm_v), (no, pm_o), (ng, pm_g), (nu, pm_u), (nd, pm_d) = runner.layers[i]
                        hn = runner._rmsnorm_f16(h, runner.in_norm_w[i], runner.eps)
                        f16_lib.rht128_f16(hn, runner.signs_4096, rot4)
                        f16_lib.fused_qkv_f16(rot4, pm_q, runner._prefix("q4tier", nq, pm_q), pm_k, runner._prefix("q4tier", nk, pm_k), pm_v, runner._prefix("q4tier", nv, pm_v), qb, kb, vb)
                        q = qb.view(1, seq, 32, 128).transpose(1, 2)
                        k = kb.view(1, seq, 8, 128).transpose(1, 2)
                        v = vb.view(1, seq, 8, 128).transpose(1, 2)
                        q = (q * cos) + (rotate_half(q) * sin)
                        k = (k * cos) + (rotate_half(k) * sin)
                        kr = k.unsqueeze(2).expand(1, 8, 4, seq, 128).reshape(1, 32, seq, 128)
                        vr = v.unsqueeze(2).expand(1, 8, 4, seq, 128).reshape(1, 32, seq, 128)
                        sc = t.matmul(q, kr.transpose(-1, -2)) * runner.inv_sqrt_128 + causal
                        pr = F.softmax(sc, dim=-1, dtype=t.float32).to(t.float16)
                        ao = t.matmul(pr, vr).transpose(1, 2).reshape(seq, 4096).contiguous()
                        f16_lib.rht128_f16(ao, runner.signs_4096, rot4)
                        f16_lib.gemv_f16(rot4, pm_o, runner._prefix("q4tier", no, pm_o), ob)
                        h = h + ob
                        hn2 = runner._rmsnorm_f16(h, runner.post_norm_w[i], runner.eps)
                        f16_lib.rht128_f16(hn2, runner.signs_4096, rot4)
                        f16_lib.fused_gate_up_silu_f16(rot4, pm_g, runner._prefix("q4tier", ng, pm_g), pm_u, runner._prefix("q4tier", nu, pm_u), mb)
                        f16_lib.rht128_f16(mb, runner.signs_14336, rot14)
                        f16_lib.gemv_f16(rot14, pm_d, runner._prefix("q4tier", nd, pm_d), db)
                        h = h + db
                    hf = runner._rmsnorm_f16(h, runner.norm_w, runner.eps)
                    f16_lib.rht128_f16(hf, runner.signs_4096, rot4)
                    f16_lib.gemv_f16(rot4, lm_head_pm, 3, lb)
                    logits = lb.double()
                    loss = logits.logsumexp(-1) - logits.gather(1, lbl[:, None])[:, 0]
                    rows_nll.append(loss.cpu().numpy())
            t.cuda.synchronize()
            arr = np.stack(rows_nll)
            v_res["g42_q4tier_p3_lmhead_ppl"] = float(np.exp(arr.mean()))
            print(f"  [HARP-Q {round_tag} p3_lmhead] G42 32-doc q4tier PPL = {v_res['g42_q4tier_p3_lmhead_ppl']:.4f} (vs FP16 lm_head 9.0346)", flush=True)

        out["variants"][vname] = v_res
        del runner
        t.cuda.empty_cache()
        gc.collect()

    del net, packed_map, lm_head_pm, bank
    t.cuda.empty_cache()
    gc.collect()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--bench-bin", type=Path, required=True)
    p.add_argument("--llama-bench", type=Path, required=True)
    p.add_argument("--llama-lib-dir", type=Path, required=True)
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--tok-dir", type=Path, required=True)
    p.add_argument("--g42-dir", type=Path, required=True)
    p.add_argument("--pack-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    a = p.parse_args()

    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)

    # STRICT EXCLUSIVE-GPU PRE-CHECK via host nvidia-smi
    tel_start = query_gpu_telemetry(a.gpu_uuid)
    print(f"PRE-CHECK GPU {tel_start['index']} ({tel_start['uuid']}): used={tel_start['memory_used_mib']} MiB, util={tel_start['utilization_gpu_pct']}%, temp={tel_start['temperature_c']}C, exclusive_idle={tel_start['exclusive_idle']}", flush=True)
    assert tel_start["exclusive_idle"], f"GPU is NOT exclusively idle: {tel_start}"

    # G59: Official Exclusive-GPU sm_89 microbenchmark (14,336 x 4,096, p1..p4)
    g59 = {}
    for pref in (1, 2, 3, 4):
        raw = subprocess.check_output(
            [
                str(a.bench_bin),
                "--rows", "14336",
                "--columns", "4096",
                "--prefix", str(pref),
                "--warmup", "30",
                "--iterations", "200",
                "--repeats", "7",
                "--json",
            ],
            text=True,
        )
        rec = json.loads(raw)
        rec["host_nvidia_smi_exclusive_verified"] = True
        g59[f"p{pref}"] = rec
        (a.out / f"bench_g59_excl_p{pref}.json").write_text(json.dumps(rec, indent=2))
        print(
            f"G59 EXCL [p{pref}] median={rec['sym_median_us']:.3f} us (p95={rec['sym_p95_us']:.3f} us) | "
            f"{rec['sym_effective_gbps']:.1f} GB/s | {rec['speedup_sym_vs_legacy']:.2f}x vs legacy",
            flush=True,
        )

    # G60: Interleaved A1 -> B1 -> B2 -> A2 Exclusive-GPU ABBA Benchmark
    # Note: we run HARP-Q in a fresh subprocess per round so PyTorch's CUDA context completely releases GPU VRAM
    # before llama-bench starts (true zero-overlap exclusive execution!).
    abba_rounds = {}
    telemetry_log = {"start": tel_start}

    for tag, kind in (("A1", "llama"), ("B1", "harpq"), ("B2", "harpq"), ("A2", "llama")):
        tel_pre = query_gpu_telemetry(a.gpu_uuid)
        assert tel_pre["exclusive_idle"], f"GPU not idle before {tag}: {tel_pre}"
        telemetry_log[f"before_{tag}"] = tel_pre
        print(f"\n=== ABBA ROUND {tag} ({kind}) | pre-VRAM={tel_pre['memory_used_mib']} MiB, temp={tel_pre['temperature_c']}C ===", flush=True)
        if kind == "llama":
            abba_rounds[tag] = run_llama_bench_round(a.llama_bench, a.llama_lib_dir, a.gguf, tag)
        else:
            # Execute HARP-Q round inside isolated subprocess so CUDA context fully tears down before A2!
            sub_out = a.out / f"tmp_harpq_{tag}.json"
            cmd = [
                "python3", "-c",
                (
                    "import argparse, json; from pathlib import Path; "
                    "from run_g60_exclusive_abba import run_harpq_round; "
                    "ns = argparse.Namespace("
                    f"so_path=Path({str(a.so_path)!r}), gguf=Path({str(a.gguf)!r}), "
                    f"lib=Path({str(a.lib)!r}), tok_dir=Path({str(a.tok_dir)!r}), "
                    f"g42_dir=Path({str(a.g42_dir)!r}), pack_dir=Path({str(a.pack_dir)!r}), seed={a.seed}); "
                    f"res = run_harpq_round(ns, {tag!r}, {tag == 'B1'}); "
                    f"Path({str(sub_out)!r}).write_text(json.dumps(res))"
                ),
            ]
            subprocess.run(cmd, check=True)
            abba_rounds[tag] = json.loads(sub_out.read_text())
            sub_out.unlink()
        time.sleep(2)
        tel_post = query_gpu_telemetry(a.gpu_uuid)
        assert tel_post["exclusive_idle"], f"GPU did not return to idle after {tag}: {tel_post}"
        telemetry_log[f"after_{tag}"] = tel_post

    # Pool ABBA summaries (A1+A2 vs B1+B2)
    llama_pooled = {}
    for case in abba_rounds["A1"]:
        all_s = abba_rounds["A1"][case]["samples_ts"] + abba_rounds["A2"][case]["samples_ts"]
        llama_pooled[case] = {
            "a1_median_ts": round(abba_rounds["A1"][case]["median_ts"], 2),
            "a2_median_ts": round(abba_rounds["A2"][case]["median_ts"], 2),
            "pooled_median_ts": round(float(np.median(all_s)), 2),
            "pooled_mean_ts": round(float(np.mean(all_s)), 2),
            "pooled_std_ts": round(float(np.std(all_s)), 2),
            "n_samples": len(all_s),
        }

    harpq_pooled = {}
    for vname in ("fp16_lmhead", "p3_lmhead"):
        harpq_pooled[vname] = {"peak_vram_gb": abba_rounds["B1"]["variants"][vname]["peak_vram_gb"], "tiers": {}}
        if "g42_q4tier_p3_lmhead_ppl" in abba_rounds["B1"]["variants"][vname]:
            harpq_pooled[vname]["g42_q4tier_p3_lmhead_ppl"] = abba_rounds["B1"]["variants"][vname]["g42_q4tier_p3_lmhead_ppl"]
        for tname in abba_rounds["B1"]["variants"][vname]["tiers"]:
            harpq_pooled[vname]["tiers"][tname] = {}
            for gl in ("tg64_d16", "tg128_d16"):
                s1 = abba_rounds["B1"]["variants"][vname]["tiers"][tname][gl]["samples_ts"]
                s2 = abba_rounds["B2"]["variants"][vname]["tiers"][tname][gl]["samples_ts"]
                all_s = s1 + s2
                med = float(np.median(all_s))
                ref_fa0 = llama_pooled[f"{gl}_fa0"]["pooled_median_ts"]
                ref_fa1 = llama_pooled[f"{gl}_fa1"]["pooled_median_ts"]
                best_llama = max(ref_fa0, ref_fa1)
                harpq_pooled[vname]["tiers"][tname][gl] = {
                    "b1_median_ts": round(float(np.median(s1)), 2),
                    "b2_median_ts": round(float(np.median(s2)), 2),
                    "pooled_median_ts": round(med, 2),
                    "pooled_mean_ts": round(float(np.mean(all_s)), 2),
                    "pooled_std_ts": round(float(np.std(all_s)), 2),
                    "ms_per_tok": round(1000.0 / med, 3),
                    "ratio_vs_best_llama_q4km": round(med / best_llama, 4),
                    "pct_vs_best_llama_q4km": round(100.0 * (med - best_llama) / best_llama, 2),
                    "n_samples": len(all_s),
                }

    receipt = {
        "experiment": "G59_G60_official_exclusive_gpu_abba_llama_vs_harpq",
        "gpu_uuid": a.gpu_uuid,
        "host_nvidia_smi_exclusive_verified": True,
        "all_rounds_pre_post_idle_verified": True,
        "libharpq_sym_gemv_sha256": digest(a.so_path),
        "llama_bench_sha256": digest(a.llama_bench),
        "gguf_sha256": digest(a.gguf),
        "telemetry": telemetry_log,
        "g59_exclusive_kernel_benchmark": g59,
        "g60_abba_rounds": abba_rounds,
        "g60_llama_pooled": llama_pooled,
        "g60_harpq_pooled": harpq_pooled,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (a.out / "receipt_g60_exclusive_abba.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    print(f"\nG59+G60 OFFICIAL EXCLUSIVE-GPU ABBA COMPLETE in {receipt['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
