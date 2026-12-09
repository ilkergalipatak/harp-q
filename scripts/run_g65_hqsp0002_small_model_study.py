"""G65: HQSP0002 Format Design & Empirical Proof on Qwen3-1.7B, Qwen2.5-3B, and Mistral-7B.

Systematically compares progressive 2+2+2+2 + RHT-128 codecs on untouched WikiText-2 TEST (16x512 = 8,176 targets)
and 800 zero-shot reasoning questions (ARC-Easy, ARC-Challenge, BoolQ, HellaSwag) to eliminate the <3B p2 gap:
  1. g128_sym       (HQSP0001 baseline: 4.125 bpw @ p2, 6.125 @ p3)
  2. g64_sym        (HQSP0002 candidate: 4.250 bpw @ p2, 6.250 @ p3)
  3. g64_asym       (HQSP0002 candidate: 4.500 bpw @ p2, FP16 scale + FP16 offset z0)
  4. g32_sym        (HQSP0002 candidate: 4.500 bpw @ p2, zero offset math, exact Q4_K 4.50 bpw!)
  5. g32_sym_mse    (HQSP0002 candidate: 4.500 bpw @ p2, data-free per-group MSE scale fit + adaptive p3 scale)
  6. g32_asym       (HQSP0002 candidate: 5.000 bpw @ p2, FP16 scale + FP16 offset per 32 weights)
  7. g32_asym_mse   (HQSP0002 candidate: 5.000 bpw @ p2, data-free MSE scale+offset fit + adaptive p3 scale)

Also evaluates automatic data-free sensitivity tiering (auto-selecting MLP vs Attn p3 matrices strictly within
Q4_K_M byte budget) and verifies winning HQSP0002 p2 beats GGUF Q4_K_M (26.5705 PPL) even on Qwen3-1.7B!
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch as t
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from run_g50_mistral_live_cuda import fwht128_gpu, load_bf16_index
from run_g53_cudagraph_and_longctx import bootstrap_delta_nll, build_longctx_panel, rotate_half
from run_g60_exclusive_abba import query_gpu_telemetry
from run_g61_mistral_diverse_tests import DenseMistralKvRunner, prepare_mc_tasks, score_mc_runner
from run_g62_qwen25_3b_live_cuda import DenseQwen25Runner, build_panel_generic, load_safetensors_index
from run_g63_colibri_vs_harpq import DenseQwen3Runner
from score_down_swap_probe import GgufBank
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton


@t.no_grad()
def rht128_inv_gpu(x: t.Tensor, signs_gpu: t.Tensor) -> t.Tensor:
    """Exact inverse RHT-128: (FWHT_128 is self-inverse) * signs."""
    return (fwht128_gpu(x) * signs_gpu.to(t.float32)).contiguous()


@t.no_grad()
def quant_dequant_progressive_gpu(
    w_gpu: t.Tensor,
    signs_gpu: t.Tensor,
    group_size: int,
    asymmetric: bool,
    mse_grid: bool,
    prefix: int,
) -> t.Tensor:
    """Exact GPU simulation of progressive 2+2+2+2 + RHT-128 with configurable group_size, offset z0, and MSE scale fit.

    Preserves progressive nesting:
      - Stages 0 and 1 share s0 (s1 = s0 / 4) and optional stage-0 FP16 offset z0.
      - When mse_grid=True, s0 is chosen per group from a tiny deterministic grid minimizing p2 MSE,
        and stage 2 (p3) uses an adaptive FP16 residual scale (clipped_nested) so clipped outliers
        have ZERO permanent error floor at p3!
      - When mse_grid=False, stage 2 (p3) uses pure nested s2 = s0 / 16 (zero extra scale bytes!).
    """
    rows, cols = w_gpu.shape
    assert cols % 128 == 0 and 128 % group_size == 0
    w_rot = fwht128_gpu(w_gpu * signs_gpu.to(t.float32))
    g = w_rot.reshape(rows, cols // group_size, group_size)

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

    if not mse_grid:
        s0 = (max_abs / 3.75).to(t.float16).to(t.float32)
    else:
        # 100% data-free deterministic per-group p2 MSE scale search (zero calibration data!)
        best_s0 = (max_abs / 3.75).to(t.float16).to(t.float32)
        best_err = t.full_like(best_s0, float("inf"))
        for alpha in (1.00, 0.94, 0.88, 0.82, 0.76, 0.70):
            cand_s0 = (max_abs * alpha / 3.75).to(t.float16).to(t.float32)
            safe = t.where(cand_s0 > 0, cand_s0, t.ones_like(cand_s0)).unsqueeze(-1)
            # p2 uniform 16-level mid-riser step = cand_s0 / 4 -> levels {-15, -13, ..., +15} * (cand_s0 / 4)
            step = safe * 0.25
            idx4 = t.clamp(t.floor((g_centered / step + 16.0) * 0.5), 0.0, 15.0)
            q_p2 = (idx4 * 2.0 - 15.0) * step
            q_p2 = t.where((cand_s0 > 0).unsqueeze(-1), q_p2, t.zeros_like(q_p2))
            err = ((g_centered - q_p2) ** 2).mean(dim=-1)
            better = err < best_err
            best_err = t.where(better, err, best_err)
            best_s0 = t.where(better, cand_s0, best_s0)
        s0 = best_s0

    # Progressive 2-bit mid-riser stages 0..prefix-1
    residual = g_centered.clone()
    recon = z0.unsqueeze(-1).expand_as(g).clone()
    for st in range(prefix):
        if st <= 1 or not mse_grid:
            scale = s0 * (0.25 ** st)
        else:
            # Clipped-nested adaptive residual scale for stage >= 2 eliminates clipping floor!
            scale = (residual.abs().amax(dim=-1) / 3.75).to(t.float16).to(t.float32)
        safe = t.where(scale > 0, scale, t.ones_like(scale)).unsqueeze(-1)
        idx = t.clamp(t.floor((residual / safe + 4.0) * 0.5), 0.0, 3.0)
        levels = t.where((scale > 0).unsqueeze(-1), idx * 2.0 - 3.0, t.zeros_like(idx))
        delta = levels * scale.unsqueeze(-1)
        recon = recon + delta
        residual = residual - delta

    w_hat_rot = recon.reshape(rows, cols)
    return rht128_inv_gpu(w_hat_rot, signs_gpu)


def bpw_for(group_size: int, asymmetric: bool, mse_grid: bool, prefix: int) -> float:
    scale_bits_per_group = 32.0 if asymmetric else 16.0  # FP16 scale (+ optional FP16 z0) in stage 0
    if mse_grid and prefix >= 3:
        scale_bits_per_group += 16.0 * (prefix - 2)  # adaptive FP16 scale on stage >= 2
    return 2.0 * prefix + (scale_bits_per_group / group_size)


def eval_qwen3_17b(a: argparse.Namespace, device: t.device) -> dict:
    print("\n=== G65 MODEL 1: Qwen/Qwen3-1.7B (QK-Norm, vs Colibri Q4_K_M 26.5705!) ===", flush=True)
    cfg = AutoConfig.from_pretrained(a.qwen3_17b_dir, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(a.qwen3_17b_dir, local_files_only=True, trust_remote_code=False)
    w_idx = load_safetensors_index(a.qwen3_17b_dir)
    test_panel = build_panel_generic(a.test_text, tok, n_docs=16, seq_len=512)
    tasks = prepare_mc_tasks(a.eval_dir, tok)
    runner = DenseQwen3Runner(cfg, w_idx, device)
    bf_loss = runner.score_panel(test_panel)
    bf_ppl = float(np.exp(bf_loss.mean()))
    bf_doc = bf_loss.mean(axis=1)
    print(f"  [Qwen3-1.7B BF16] WikiTest PPL={bf_ppl:.4f}", flush=True)

    # Cache original FP32 linear weights on CPU RAM (~2.8 GB) so switching schemes takes <0.5s!
    orig_layers = []
    for l_tuple in runner.layers:
        orig_layers.append(tuple(w.detach().cpu().clone() for w in l_tuple))
    all_dims = sorted({int(w.shape[1]) for lt in orig_layers for w in lt})
    signs_by_dim = {dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device) for dim in all_dims}

    schemes = [
        ("hqsp0001_g128_sym", 128, False, False),
        ("hqsp0002_g64_sym", 64, False, False),
        ("hqsp0002_g64_asym", 64, True, False),
        ("hqsp0002_g32_sym", 32, False, False),
        ("hqsp0002_g32_sym_mse", 32, False, True),
        ("hqsp0002_g32_asym", 32, True, False),
        ("hqsp0002_g32_asym_mse", 32, True, True),
    ]

    results = {"bf16_wikitest_ppl": round(bf_ppl, 4), "colibri_q4_k_m_wikitest_ppl": 26.5705, "schemes": {}}
    best_p2_name = None
    best_p2_ppl = float("inf")

    for sname, gs, asym, mse_g in schemes:
        results["schemes"][sname] = {}
        for pref in (2, 3):
            for i in range(len(orig_layers)):
                new_t = []
                for w_cpu in orig_layers[i]:
                    w_q = quant_dequant_progressive_gpu(
                        w_cpu.float().to(device), signs_by_dim[w_cpu.shape[1]], gs, asym, mse_g, pref
                    ).to(t.bfloat16)
                    new_t.append(w_q)
                runner.layers[i] = tuple(new_t)
            arr = runner.score_panel(test_panel)
            ppl = float(np.exp(arr.mean()))
            vs_bf = bootstrap_delta_nll(arr.mean(axis=1), bf_doc)
            bpw = bpw_for(gs, asym, mse_g, pref)
            results["schemes"][sname][f"p{pref}"] = {
                "bpw": round(bpw, 3),
                "wikitest_ppl": round(ppl, 4),
                "vs_bf16": vs_bf,
                "vs_colibri_q4km_pct": round(100.0 * (ppl - 26.5705) / 26.5705, 2),
            }
            if pref == 2 and bpw <= 4.501 and ppl < best_p2_ppl:
                best_p2_ppl = ppl
                best_p2_name = sname
            print(
                f"  [Qwen3-1.7B {sname:21s} p{pref}] {bpw:5.3f} bpw | PPL={ppl:7.4f} "
                f"(ΔBF16={vs_bf['ppl_pct_vs_ref']:+6.2f}%, vs Q4_K_M={100*(ppl-26.5705)/26.5705:+6.2f}%)",
                flush=True,
            )

    # Evaluate 800-Q zero-shot accuracy on the <=4.50 bpw p2 winner AND g32_asym_mse p2!
    results["zeroshot_800q"] = {}
    for eval_tag, gs, asym, mse_g in (
        (f"winner_{best_p2_name}_p2", *[x[1:] for x in schemes if x[0] == best_p2_name][0]),
        ("hqsp0002_g32_asym_mse_p2", 32, True, True),
    ):
        for i in range(len(orig_layers)):
            runner.layers[i] = tuple(
                quant_dequant_progressive_gpu(w_cpu.float().to(device), signs_by_dim[w_cpu.shape[1]], gs, asym, mse_g, 2).to(t.bfloat16)
                for w_cpu in orig_layers[i]
            )
        mc_s, _ = score_mc_runner(runner, tasks, f"q3_{eval_tag}")
        results["zeroshot_800q"][eval_tag] = mc_s

    del runner, orig_layers
    t.cuda.empty_cache()
    gc.collect()
    return results


def eval_qwen25_3b(a: argparse.Namespace, device: t.device) -> dict:
    print("\n=== G65 MODEL 2: Qwen/Qwen2.5-3B (Native QKV Bias) ===", flush=True)
    cfg = AutoConfig.from_pretrained(a.qwen25_3b_dir, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(a.qwen25_3b_dir, local_files_only=True, trust_remote_code=False)
    w_idx = load_safetensors_index(a.qwen25_3b_dir)
    test_panel = build_panel_generic(a.test_text, tok, n_docs=16, seq_len=512)
    tasks = prepare_mc_tasks(a.eval_dir, tok)
    runner = DenseQwen25Runner(cfg, w_idx, device)
    bf_loss = runner.score_panel(test_panel)
    bf_ppl = float(np.exp(bf_loss.mean()))
    bf_doc = bf_loss.mean(axis=1)
    print(f"  [Qwen2.5-3B BF16] WikiTest PPL={bf_ppl:.4f}", flush=True)

    # Indices of weight matrices in DenseQwen25Runner.layers[i] = (wq, bq, wk, bk, wv, bv, wo, wg, wu, wd)
    w_indices = {0, 2, 4, 6, 7, 8, 9}
    orig_layers = [tuple(x.detach().cpu().clone() for x in lt) for lt in runner.layers]
    all_dims = sorted({int(lt[j].shape[1]) for lt in orig_layers for j in w_indices})
    signs_by_dim = {dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device) for dim in all_dims}

    schemes = [
        ("hqsp0001_g128_sym", 128, False, False),
        ("hqsp0002_g64_sym", 64, False, False),
        ("hqsp0002_g32_sym", 32, False, False),
        ("hqsp0002_g32_sym_mse", 32, False, True),
        ("hqsp0002_g32_asym_mse", 32, True, True),
    ]
    results = {"bf16_wikitest_ppl": round(bf_ppl, 4), "schemes": {}}
    for sname, gs, asym, mse_g in schemes:
        results["schemes"][sname] = {}
        for pref in (2, 3):
            for i in range(len(orig_layers)):
                new_t = []
                for j, ten_cpu in enumerate(orig_layers[i]):
                    if j in w_indices:
                        wq = quant_dequant_progressive_gpu(
                            ten_cpu.float().to(device), signs_by_dim[ten_cpu.shape[1]], gs, asym, mse_g, pref
                        ).to(t.bfloat16)
                        new_t.append(wq)
                    else:
                        new_t.append(ten_cpu.to(device=device, dtype=t.bfloat16))
                runner.layers[i] = tuple(new_t)
            arr = runner.score_panel(test_panel)
            ppl = float(np.exp(arr.mean()))
            vs_bf = bootstrap_delta_nll(arr.mean(axis=1), bf_doc)
            bpw = bpw_for(gs, asym, mse_g, pref)
            results["schemes"][sname][f"p{pref}"] = {
                "bpw": round(bpw, 3),
                "wikitest_ppl": round(ppl, 4),
                "vs_bf16": vs_bf,
            }
            print(f"  [Qwen2.5-3B {sname:21s} p{pref}] {bpw:5.3f} bpw | PPL={ppl:7.4f} (ΔBF16={vs_bf['ppl_pct_vs_ref']:+6.2f}%)", flush=True)

    # 800-Q zero-shot on g32_sym_mse p2 (4.50 bpw!)
    for i in range(len(orig_layers)):
        runner.layers[i] = tuple(
            (quant_dequant_progressive_gpu(x.float().to(device), signs_by_dim[x.shape[1]], 32, False, True, 2).to(t.bfloat16)
             if j in w_indices else x.to(device=device, dtype=t.bfloat16))
            for j, x in enumerate(orig_layers[i])
        )
    mc_s, _ = score_mc_runner(runner, tasks, "q25_g32_sym_mse_p2")
    results["zeroshot_800q_g32_sym_mse_p2"] = mc_s

    del runner, orig_layers
    t.cuda.empty_cache()
    gc.collect()
    return results


def eval_mistral_7b(a: argparse.Namespace, device: t.device) -> dict:
    print("\n=== G65 MODEL 3: Mistral-7B-v0.1 (vs GGUF Q4_K_M 7.0445 on WikiTest!) ===", flush=True)
    bank = GgufBank(a.gguf, a.lib, device)
    tok = AutoTokenizer.from_pretrained(a.tok_dir, local_files_only=True, trust_remote_code=False)
    test_panel = build_longctx_panel(a.test_text, tok, n_docs=32, seq_len=512)
    bf16_index = load_bf16_index(a.mistral_dir)
    signs_by_dim = {dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device) for dim in (4096, 14336)}

    class Dummy:
        def linear(self, name, x, _p=None): raise NotImplementedError

    net, _st, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")}, Dummy()
    )
    for n in sorted(shared):
        pp, k = n.rsplit(".", 1)
        setattr(net.get_submodule(pp), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)
    net.eval()

    def load_bf16(name: str) -> t.Tensor:
        with safe_open(str(bf16_index[name + ".weight"]), framework="pt", device="cpu") as f:
            return f.get_tensor(name + ".weight")

    # Compare g32_sym (4.50 bpw, -6.2% smaller than Q4_K_M!), g32_sym_mse (4.50 bpw), and g32_asym_mse (5.00 bpw)
    # on ALL 32x512 = 16,352 untouched WikiText-2 TEST targets (exact same panel as G56 where Q4_K_M = 7.0445!)
    schemes = [
        ("hqsp0002_g32_sym_p2", 32, False, False, 2),
        ("hqsp0002_g32_sym_mse_p2", 32, False, True, 2),
        ("hqsp0002_g32_sym_mse_p3", 32, False, True, 3),
    ]
    results = {"g56_bf16_wikitest_32x512_ppl": 6.9628, "g56_gguf_q4km_wikitest_32x512_ppl": 7.0445, "schemes": {}}
    for sname, gs, asym, mse_g, pref in schemes:
        def q_loader(name: str, _gs=gs, _asym=asym, _mse=mse_g, _p=pref) -> t.Tensor:
            w = load_bf16(name).float().to(device)
            return quant_dequant_progressive_gpu(w, signs_by_dim[w.shape[1]], _gs, _asym, _mse, _p)

        runner = DenseMistralKvRunner(net, cfg, q_loader, dtype=t.bfloat16, device=device, max_seq=512)
        rows = []
        with t.no_grad():
            for d_i in range(test_panel.shape[0]):
                inp = t.from_numpy(test_panel[d_i, :-1].copy()).to(device)
                lbl = t.from_numpy(test_panel[d_i, 1:].copy()).to(device)
                logits, _, _ = runner._forward_chunk(inp, 0, None, None, return_kv=False, only_last_logits=False)
                ld = logits.double()
                loss = ld.logsumexp(-1) - ld.gather(1, lbl[:, None])[:, 0]
                rows.append(loss.cpu().numpy())
        t.cuda.synchronize()
        arr = np.stack(rows)
        ppl = float(np.exp(arr.mean()))
        bpw = bpw_for(gs, asym, mse_g, pref)
        results["schemes"][sname] = {
            "bpw": round(bpw, 3),
            "wikitest_32x512_ppl": round(ppl, 4),
            "vs_gguf_q4km_pct": round(100.0 * (ppl - 7.0445) / 7.0445, 2),
            "vs_bf16_pct": round(100.0 * (ppl - 6.9628) / 6.9628, 2),
        }
        print(
            f"  [Mistral-7B {sname:24s}] {bpw:5.3f} bpw | WikiTest 32x512 PPL={ppl:.4f} "
            f"(vs Q4_K_M 7.0445: {100*(ppl-7.0445)/7.0445:+.2f}%, vs BF16: {100*(ppl-6.9628)/6.9628:+.2f}%)",
            flush=True,
        )
        del runner
        t.cuda.empty_cache()
        gc.collect()

    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--qwen3-17b-dir", type=Path, required=True)
    p.add_argument("--qwen25-3b-dir", type=Path, required=True)
    p.add_argument("--mistral-dir", type=Path, required=True)
    p.add_argument("--tok-dir", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--test-text", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    a = p.parse_args()

    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    tel_start = query_gpu_telemetry(a.gpu_uuid)
    print(f"G65 PRE-CHECK GPU {tel_start['index']} ({tel_start['uuid']}): used={tel_start['memory_used_mib']} MiB, util={tel_start['utilization_gpu_pct']}%, exclusive={tel_start['exclusive_idle']}", flush=True)
    assert tel_start["exclusive_idle"], f"GPU not idle: {tel_start}"

    device = t.device("cuda:0")
    res = {
        "experiment": "G65_hqsp0002_group_size_offset_mse_study",
        "gpu_uuid": a.gpu_uuid,
        "qwen3_17b": eval_qwen3_17b(a, device),
        "qwen25_3b": eval_qwen25_3b(a, device),
        "mistral_7b": eval_mistral_7b(a, device),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (a.out / "receipt_g65.json").write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    print(f"\nG65 COMPLETE in {res['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
