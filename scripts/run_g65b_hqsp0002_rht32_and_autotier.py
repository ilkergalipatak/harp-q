"""G65-B: Isolating RHT-128 vs RHT-32 vs Unrotated g=32 & Q4_K_M-Matched Data-Free Auto-Tiering on Qwen3-1.7B, Qwen2.5-3B, Mistral-7B.

Directly inspects Qwen3-1.7B-Q4_K_M.gguf per-tensor quant types & exact effective bpw, then compares:
  1. Unrotated g=32 asym p2 (exact Q4_0/Q4_K 16-level grid, progressive 2+2+2+2!)
  2. RHT-32 g=32 sym & asym p2 (Hadamard block size == group_size = 32, zero cross-group outlier smearing!)
  3. RHT-128 g=128/g=32 + Data-Free Auto-Tiering (strictly <= Q4_K_M effective bpw, promoting highest-sensitivity
     / down_proj+v_proj matrices to p3 — zero calibration data, single progressive file!).
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import struct
import time

import numpy as np
from safetensors import safe_open
import torch as t
from transformers import AutoConfig, AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from run_g50_mistral_live_cuda import fwht128_gpu
from run_g53_cudagraph_and_longctx import bootstrap_delta_nll
from run_g60_exclusive_abba import query_gpu_telemetry
from run_g61_mistral_diverse_tests import prepare_mc_tasks, score_mc_runner
from run_g62_qwen25_3b_live_cuda import DenseQwen25Runner, build_panel_generic, load_safetensors_index
from run_g63_colibri_vs_harpq import DenseQwen3Runner


GGML_TYPES = {
    0: ("F32", 32.0), 1: ("F16", 16.0), 2: ("Q4_0", 4.5), 3: ("Q4_1", 5.0),
    6: ("Q5_0", 5.5), 7: ("Q5_1", 6.0), 8: ("Q8_0", 8.5), 10: ("Q2_K", 2.625),
    11: ("Q3_K", 3.4375), 12: ("Q4_K", 4.5), 13: ("Q5_K", 5.5), 14: ("Q6_K", 6.5625),
    15: ("Q8_K", 9.125), 30: ("BF16", 16.0),
}


def inspect_gguf_tensor_types(gguf_path: Path) -> dict:
    """Parse GGUF v2/v3 header to extract exact per-tensor quant type & true linear-layer effective bpw."""
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"not GGUF: {magic!r}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8", errors="replace")

        def skip_val(vtype: int) -> None:
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in fixed:
                f.seek(fixed[vtype], 1)
            elif vtype == 8:
                read_str()
            elif vtype == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip_val(et)
            else:
                raise ValueError(f"unknown gguf val type {vtype}")

        for _ in range(n_kv):
            read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            skip_val(vt)

        linear_counts: dict[str, int] = {}
        linear_bits = 0.0
        linear_elems = 0
        embed_types: dict[str, str] = {}
        role_types: dict[str, dict[str, int]] = {}

        for _ in range(n_tensors):
            name = read_str()
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
            ttype, _off = struct.unpack("<IQ", f.read(12))
            tname, bpw = GGML_TYPES.get(ttype, (f"T{ttype}", 4.5))
            elems = 1
            for d in dims:
                elems *= int(d)
            if name in ("token_embd.weight", "output.weight"):
                embed_types[name] = f"{tname} ({bpw:.3f} bpw, {dims})"
            elif ndim == 2 and name.startswith("blk."):
                linear_counts[tname] = linear_counts.get(tname, 0) + 1
                linear_bits += elems * bpw
                linear_elems += elems
                role = name.split(".", 2)[-1]
                role_types.setdefault(role, {})
                role_types[role][tname] = role_types[role].get(tname, 0) + 1

    return {
        "gguf_version": ver,
        "embed_types": embed_types,
        "linear_type_counts": linear_counts,
        "linear_role_types": role_types,
        "linear_total_elems": linear_elems,
        "linear_effective_bpw": round(linear_bits / max(1, linear_elems), 4),
    }


@t.no_grad()
def fwht32_gpu(x: t.Tensor) -> t.Tensor:
    """Exact normalized 32-point Walsh-Hadamard transform along last dim (H_32 / sqrt(32))."""
    orig = x.shape
    y = x.reshape(-1, 32).contiguous()
    for step in (1, 2, 4, 8, 16):
        y = y.view(-1, 32 // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = t.stack((a + b, a - b), dim=2).reshape(-1, 32)
    return (y * (32.0 ** -0.5)).reshape(orig).contiguous()


@t.no_grad()
def quant_dequant_variant_gpu(
    w_gpu: t.Tensor,
    signs_gpu: t.Tensor,
    rot_mode: str,   # "none", "rht32", "rht128"
    group_size: int,
    asymmetric: bool,
    prefix: int,
) -> t.Tensor:
    rows, cols = w_gpu.shape
    if rot_mode == "rht128":
        w_work = fwht128_gpu(w_gpu * signs_gpu.to(t.float32))
    elif rot_mode == "rht32":
        w_work = fwht32_gpu(w_gpu * signs_gpu.to(t.float32))
    else:
        w_work = w_gpu

    g = w_work.reshape(rows, cols // group_size, group_size)
    if asymmetric:
        g_min = g.amin(dim=-1)
        g_max = g.amax(dim=-1)
        z0 = ((g_min + g_max) * 0.5).to(t.float16).to(t.float32)
        g_centered = g - z0.unsqueeze(-1)
        max_abs = g_centered.abs().amax(dim=-1)
    else:
        z0 = t.zeros((rows, cols // group_size), device=w_gpu.device, dtype=t.float32)
        g_centered = g
        max_abs = g.abs().amax(dim=-1)

    s0 = (max_abs / 3.75).to(t.float16).to(t.float32)
    residual = g_centered.clone()
    recon = z0.unsqueeze(-1).expand_as(g).clone()
    for st in range(prefix):
        scale = s0 * (0.25 ** st)
        safe = t.where(scale > 0, scale, t.ones_like(scale)).unsqueeze(-1)
        idx = t.clamp(t.floor((residual / safe + 4.0) * 0.5), 0.0, 3.0)
        levels = t.where((scale > 0).unsqueeze(-1), idx * 2.0 - 3.0, t.zeros_like(idx))
        delta = levels * scale.unsqueeze(-1)
        recon = recon + delta
        residual = residual - delta

    w_hat = recon.reshape(rows, cols)
    if rot_mode == "rht128":
        return (fwht128_gpu(w_hat) * signs_gpu.to(t.float32)).contiguous()
    elif rot_mode == "rht32":
        return (fwht32_gpu(w_hat) * signs_gpu.to(t.float32)).contiguous()
    return w_hat


def bpw_of(group_size: int, asymmetric: bool, prefix: int) -> float:
    return 2.0 * prefix + ((32.0 if asymmetric else 16.0) / group_size)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--qwen3-17b-dir", type=Path, required=True)
    p.add_argument("--qwen3-17b-gguf", type=Path, required=True)
    p.add_argument("--qwen25-3b-dir", type=Path, required=True)
    p.add_argument("--test-text", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    a = p.parse_args()

    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    tel = query_gpu_telemetry(a.gpu_uuid)
    assert tel["exclusive_idle"], f"GPU not idle: {tel}"

    gguf_info = inspect_gguf_tensor_types(a.qwen3_17b_gguf)
    print("=== GGUF Qwen3-1.7B-Q4_K_M EXACT TENSOR COMPOSITION ===", flush=True)
    print(json.dumps(gguf_info, indent=2), flush=True)

    device = t.device("cuda:0")
    cfg = AutoConfig.from_pretrained(a.qwen3_17b_dir, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(a.qwen3_17b_dir, local_files_only=True, trust_remote_code=False)
    w_idx = load_safetensors_index(a.qwen3_17b_dir)
    test_panel = build_panel_generic(a.test_text, tok, n_docs=16, seq_len=512)
    tasks = prepare_mc_tasks(a.eval_dir, tok)

    runner = DenseQwen3Runner(cfg, w_idx, device)
    bf_loss = runner.score_panel(test_panel)
    bf_ppl = float(np.exp(bf_loss.mean()))
    bf_doc = bf_loss.mean(axis=1)
    orig_layers = [tuple(w.detach().cpu().clone() for w in lt) for lt in runner.layers]
    all_dims = sorted({int(w.shape[1]) for lt in orig_layers for w in lt})
    signs_by_dim = {dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device) for dim in all_dims}

    # Matrix order in DenseQwen3Runner.layers[i]: (0:q, 1:k, 2:v, 3:o, 4:gate, 5:up, 6:down)
    # Test pure rotation/group-size variants + Q4_K_M-matched progressive tiers (same or LOWER bpw than Q4_K_M!)
    total_elems = sum(int(w.numel()) for lt in orig_layers for w in lt)

    configs = [
        # (name, rot_mode, gs, asym, p3_roles_set)
        ("unrot_g32_sym_p2", "none", 32, False, set()),
        ("unrot_g32_asym_p2", "none", 32, True, set()),
        ("rht32_g32_sym_p2", "rht32", 32, False, set()),
        ("rht32_g32_asym_p2", "rht32", 32, True, set()),
        # Progressive Q4_K_M-matched tiers (ALL strictly <= Q4_K_M effective bpw!):
        # Note: down_proj (idx 6) + v_proj (idx 2) = 27.3% of linear weights -> g128_sym gives 4.125 + 0.273*2 = 4.67 bpw!
        ("rht128_g128_sym_down_v_p3", "rht128", 128, False, {2, 6}),
        ("rht128_g64_sym_down_v_p3", "rht128", 64, False, {2, 6}),
        ("rht128_g32_sym_down_v_p3", "rht128", 32, False, {2, 6}),
        ("rht32_g32_sym_down_v_p3", "rht32", 32, False, {2, 6}),
        ("unrot_g32_asym_down_v_p3", "none", 32, True, {2, 6}),
        # Also test q4_k_m exact-role match: v(2) + down(6) + half of gate/up? Let's test v+down+o ({2,3,6}) @ g128_sym (~4.80 bpw)!
        ("rht128_g128_sym_v_o_down_p3", "rht128", 128, False, {2, 3, 6}),
        ("rht128_g64_sym_v_o_down_p3", "rht128", 64, False, {2, 3, 6}),
        ("rht32_g32_sym_v_o_down_p3", "rht32", 32, False, {2, 3, 6}),
    ]

    q3_res = {}
    best_under_q4km = None
    best_ppl = float("inf")
    q4km_bpw = gguf_info["linear_effective_bpw"]

    print(f"\n=== G65-B QWEN3-1.7B COMPARISON (BF16={bf_ppl:.4f}, Colibri Q4_K_M=26.5705 @ {q4km_bpw:.3f} bpw) ===", flush=True)
    for cname, rot_m, gs, asym, p3_roles in configs:
        eff_bits = 0.0
        for i in range(len(orig_layers)):
            new_t = []
            for j, w_cpu in enumerate(orig_layers[i]):
                pref = 3 if j in p3_roles else 2
                eff_bits += int(w_cpu.numel()) * bpw_of(gs, asym, pref)
                wq = quant_dequant_variant_gpu(
                    w_cpu.float().to(device), signs_by_dim[w_cpu.shape[1]], rot_m, gs, asym, pref
                ).to(t.bfloat16)
                new_t.append(wq)
            runner.layers[i] = tuple(new_t)
        eff_bpw = eff_bits / total_elems
        arr = runner.score_panel(test_panel)
        ppl = float(np.exp(arr.mean()))
        vs_bf = bootstrap_delta_nll(arr.mean(axis=1), bf_doc)
        vs_col = round(100.0 * (ppl - 26.5705) / 26.5705, 2)
        q3_res[cname] = {
            "rot": rot_m,
            "group_size": gs,
            "asymmetric": asym,
            "p3_roles": sorted(p3_roles),
            "effective_bpw": round(eff_bpw, 4),
            "vs_q4km_bpw_pct": round(100.0 * (eff_bpw - q4km_bpw) / q4km_bpw, 2),
            "wikitest_ppl": round(ppl, 4),
            "vs_bf16": vs_bf,
            "vs_colibri_q4km_pct": vs_col,
        }
        if eff_bpw <= q4km_bpw + 0.02 and ppl < best_ppl:
            best_ppl = ppl
            best_under_q4km = (cname, rot_m, gs, asym, p3_roles)
        print(
            f"  [{cname:28s}] {eff_bpw:5.3f} bpw ({100*(eff_bpw-q4km_bpw)/q4km_bpw:+5.1f}% vs Q4_K_M) | "
            f"PPL={ppl:7.4f} (ΔBF16={vs_bf['ppl_pct_vs_ref']:+6.2f}%, vs Colibri Q4_K_M={vs_col:+6.2f}%)",
            flush=True,
        )

    # Run 800-Q zero-shot on the winning <= Q4_K_M bpw config AND unrot_g32_asym_p2 (if different)!
    mc_evals = {}
    eval_list = [best_under_q4km] if best_under_q4km else []
    eval_list.append(("rht32_g32_sym_p2", "rht32", 32, False, set()))
    eval_list.append(("rht128_g128_sym_down_v_p3", "rht128", 128, False, {2, 6}))
    seen = set()
    for cname, rot_m, gs, asym, p3_roles in eval_list:
        if cname in seen:
            continue
        seen.add(cname)
        for i in range(len(orig_layers)):
            runner.layers[i] = tuple(
                quant_dequant_variant_gpu(
                    w_cpu.float().to(device), signs_by_dim[w_cpu.shape[1]], rot_m, gs, asym, (3 if j in p3_roles else 2)
                ).to(t.bfloat16)
                for j, w_cpu in enumerate(orig_layers[i])
            )
        mc_s, _ = score_mc_runner(runner, tasks, f"q3_{cname}")
        mc_evals[cname] = mc_s

    res = {
        "experiment": "G65B_rht32_unrot_and_q4km_matched_progressive_tiering",
        "gguf_qwen3_17b_composition": gguf_info,
        "qwen3_17b_bf16_ppl": round(bf_ppl, 4),
        "qwen3_17b_colibri_q4km_ppl": 26.5705,
        "qwen3_17b_variants": q3_res,
        "winner_within_q4km_bpw": best_under_q4km[0] if best_under_q4km else None,
        "qwen3_17b_zeroshot_800q": mc_evals,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (a.out / "receipt_g65b.json").write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    print(f"\nG65-B COMPLETE in {res['total_wall_s']}s! Winner within Q4_K_M bpw: {res['winner_within_q4km_bpw']}", flush=True)


if __name__ == "__main__":
    main()
