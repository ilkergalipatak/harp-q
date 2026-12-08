"""G56: 100% Data-Free Δrel_MSE/Δbytes Knapsack Allocation + Untouched WikiText-2 TEST (32x512 = 16,352 targets).

Evaluates 7 operating points (5 zero-repack tiers from ONE HQSP0001 pack + native GGUF Q4_K_M + BF16)
on the completely untouched official WikiText-2 TEST split (test.parquet, 32 non-overlapping 512-token
documents = 16,352 targets) live on RTX 4090:
  1. Computes exact data-free relative MSE gain (||W - W_p2||_F^2 - ||W - W_p3||_F^2) / ||W||_F^2
     per matrix directly from weights alone (ZERO calibration text, ZERO test leakage) and selects
     q4_df_mse strictly <= GGUF Q4_K_M linear bytes (4,185,391,104 B).
  2. Scores BF16, GGUF Q4_K_M, HARP-Q p2, q4tier, q4_equal_attn, q4_df_mse, and p3 on all 16,352
     untouched WikiText-2 TEST targets with paired 32-document 95% bootstrap CIs and win counts!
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
from transformers import AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.integrity import sha256_file as digest
from harpq.symmetric_pack import SymmetricPackReader, register_native_crc32c_lib
from run_g50_mistral_live_cuda import (
    GpuPackedMatrix,
    LiveSymMistralEngine,
    SymGemvCudaLib,
    fwht128_gpu,
    load_bf16_index,
)
from run_g53_cudagraph_and_longctx import (
    bootstrap_delta_nll,
    build_longctx_panel,
    score_layerwise_gpu,
)
from score_down_swap_probe import GgufBank
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton


@t.no_grad()
def compute_datafree_rel_mse_gain(
    w_gpu: t.Tensor,
    pm: GpuPackedMatrix,
    signs_gpu: t.Tensor,
) -> tuple[float, float, float]:
    """Exact data-free relative MSE at p2 and p3 in orthogonal RHT-128 domain (zero text data!)."""
    rows, cols = w_gpu.shape
    w_rot = fwht128_gpu(w_gpu * signs_gpu.to(t.float32))
    w_norm2 = float((w_rot * w_rot).sum().item())

    # Unpack scales [tile_r, tile_c, 128] -> broadcast over [tile_r, 128, tile_c, 128] -> [rows, cols]
    s0 = pm.scale0_u16.view(t.float16).to(t.float32).reshape(rows // 128, cols // 128, 128, 1)
    s0_mat = s0.permute(0, 2, 1, 3).expand(rows // 128, 128, cols // 128, 128).reshape(rows, cols)

    def unpack_stage(code_u8: t.Tensor) -> t.Tensor:
        # code_u8: (rows, cols//4) -> (rows, cols) levels in {-3,-1,+1,+3}
        b = code_u8.to(t.int16)
        c0 = (b & 3) * 2 - 3
        c1 = ((b >> 2) & 3) * 2 - 3
        c2 = ((b >> 4) & 3) * 2 - 3
        c3 = ((b >> 6) & 3) * 2 - 3
        return t.stack((c0, c1, c2, c3), dim=-1).reshape(rows, cols).to(t.float32)

    w_p2 = s0_mat * (unpack_stage(pm.codes[0]) + 0.25 * unpack_stage(pm.codes[1]))
    w_p3 = w_p2 + (s0_mat * 0.0625) * unpack_stage(pm.codes[2])

    mse_p2 = float(((w_rot - w_p2) ** 2).sum().item()) / w_norm2
    mse_p3 = float(((w_rot - w_p3) ** 2).sum().item()) / w_norm2
    return mse_p2, mse_p3, mse_p2 - mse_p3


def select_greedy_knapsack(items: list[tuple[str, float, int]], budget_bytes: int) -> tuple[set[str], int]:
    """Deterministic data-free greedy value-per-byte selection strictly within budget_bytes."""
    ranked = sorted(items, key=lambda x: (-(x[1] / x[2]), x[0]))
    chosen = set()
    used = 0
    for name, _gain, cost in ranked:
        if used + cost <= budget_bytes:
            chosen.add(name)
            used += cost
    return chosen, used


def run(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    assert t.cuda.is_available()
    device = t.device("cuda:0")
    prop = t.cuda.get_device_properties(device)
    free_before, total_mem = t.cuda.mem_get_info(device)
    used_before_mib = (total_mem - free_before) // (1024 * 1024)
    exclusive_idle = used_before_mib <= 768
    print(f"G56 GPU: {prop.name} (sm_{prop.major}{prop.minor}) used_before={used_before_mib} MiB exclusive={exclusive_idle}", flush=True)

    assert register_native_crc32c_lib(a.so_path)
    cuda_lib = SymGemvCudaLib(a.so_path)
    bank = GgufBank(a.gguf, a.lib, device)
    tok = AutoTokenizer.from_pretrained(a.tok_dir, local_files_only=True, trust_remote_code=False)
    signs_by_dim = {
        dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device)
        for dim in (4096, 14336)
    }

    class Bridge:
        def __init__(self): self.eng = None
        def linear(self, name, x, _prefix=None): return self.eng.linear(name, x)

    adapter = Bridge()
    net, _st, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")},
        adapter,
    )
    for n in sorted(shared):
        p, k = n.rsplit(".", 1)
        setattr(net.get_submodule(p), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)
    net.eval()

    # Boot full 224 layers from HQSP0001 via O_DIRECT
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

    # STEP 1: Compute 100% DATA-FREE Δrel_MSE / Δbytes per matrix (ZERO calibration/test data!)
    gguf_bytes = sum(int(bank.ts[bank.spec[n][0]].data.nbytes) for n in order)
    meta_bytes = (a.pack_dir / "manifest.json").stat().st_size + (a.pack_dir / "index.bin").stat().st_size
    base_ref1_bytes = reader.manifest["stage_file_bytes"]["base.pack"] + reader.manifest["stage_file_bytes"]["refine-1.pack"]
    ref2_budget_bytes = gguf_bytes - base_ref1_bytes - meta_bytes
    assert ref2_budget_bytes > 0

    bf16_index = load_bf16_index(a.model_dir)
    t_df = time.perf_counter()
    df_records = []
    knapsack_items = []
    for n in order:
        with safe_open(str(bf16_index[n + ".weight"]), framework="pt", device="cpu") as f:
            w_gpu = f.get_tensor(n + ".weight").float().to(device)
        mse_p2, mse_p3, gain = compute_datafree_rel_mse_gain(w_gpu, packed_map[n], signs_by_dim[w_gpu.shape[1]])
        cost = int(reader.records[(n, 2)].aligned_bytes)
        df_records.append({
            "name": n,
            "rel_mse_p2": mse_p2,
            "rel_mse_p3": mse_p3,
            "rel_mse_gain": gain,
            "stage2_aligned_bytes": cost,
            "gain_per_mb": gain / (cost / 1e6),
        })
        knapsack_items.append((n, gain, cost))
        del w_gpu
    df_p3_set, df_ref2_used = select_greedy_knapsack(knapsack_items, ref2_budget_bytes)
    df_total_bytes = base_ref1_bytes + df_ref2_used + meta_bytes
    assert df_total_bytes <= gguf_bytes
    # Summarize chosen matrix composition by projection role
    role_counts: dict[str, int] = {}
    for n in sorted(df_p3_set):
        role = n.rsplit(".", 1)[-1]
        role_counts[role] = role_counts.get(role, 0) + 1
    print(
        f"Data-free Δrel_MSE/Δbytes knapsack ({time.perf_counter()-t_df:.1f}s): "
        f"selected {len(df_p3_set)}/224 p3 matrices, total={df_total_bytes/1e9:.4f} GB "
        f"({100*(df_total_bytes-gguf_bytes)/gguf_bytes:+.3f}% vs Q4_K_M), roles={role_counts}",
        flush=True,
    )

    # STEP 2: Build untouched WikiText-2 TEST panel (32 non-overlapping 512-token docs = 16,352 targets!)
    test_panel = build_longctx_panel(a.test_text, tok, n_docs=32, seq_len=512)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "wikitest_512t_panel_ids.npy", test_panel, allow_pickle=False)
    print(f"Untouched WikiText-2 TEST panel built: shape={test_panel.shape} ({test_panel.shape[0]*(test_panel.shape[1]-1)} targets)", flush=True)

    # Evaluate all 5 zero-repack HARP-Q operating points from ONE resident pack!
    engine = LiveSymMistralEngine(cuda_lib, packed_map, signs_by_dim)
    adapter.eng = engine

    tier_p3_sets: dict[str, set[str]] = {
        "p2": set(),
        "q4tier": q6k_tier,
        "q4_equal_attn": equal_attn_p3,
        "q4_df_mse": df_p3_set,
        "p3": set(order),
    }
    tier_disk_bytes = {
        k: base_ref1_bytes + sum(reader.records[(n, 2)].aligned_bytes for n in p3s) + meta_bytes
        for k, p3s in tier_p3_sets.items()
    }

    losses: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}
    with t.no_grad():
        for tier_name, p3s in tier_p3_sets.items():
            for n in order:
                packed_map[n].is_q6k_tier = (n in p3s)
            engine.mode = "q4tier"  # uses per-matrix is_q6k_tier flag -> 3 if in p3s else 2
            t_m = time.perf_counter()
            rows = []
            for d_i in range(test_panel.shape[0]):
                inp = t.from_numpy(test_panel[d_i : d_i + 1, :-1].copy()).to(device)
                lbl = t.from_numpy(test_panel[d_i, 1:].copy()).to(device)
                logits = net(input_ids=inp, use_cache=False).logits[0].double()
                loss = logits.logsumexp(-1) - logits.gather(1, lbl[:, None])[:, 0]
                rows.append(loss.cpu().numpy())
            t.cuda.synchronize()
            arr = np.stack(rows)
            losses[tier_name] = arr
            timings[tier_name] = round(time.perf_counter() - t_m, 2)
            np.save(a.out / f"wikitest_loss_{tier_name}.npy", arr, allow_pickle=False)
            print(
                f"WikiTest 32x512 HARP-Q [{tier_name:14s}] ({timings[tier_name]:4.1f}s, "
                f"{tier_disk_bytes[tier_name]/1e9:.3f} GB) | PPL={np.exp(arr.mean()):.4f}",
                flush=True,
            )

    # Free packed_map before layerwise GGUF Q4_K_M and BF16 baselines on the EXACT same 16,352 TEST targets
    del packed_map, engine
    adapter.eng = None
    t.cuda.empty_cache()
    gc.collect()

    t_q4 = time.perf_counter()
    arr_q4 = score_layerwise_gpu(test_panel, net, cfg, lambda name: bank.tensor(name, allow_repeat=True), device)
    losses["gguf_q4_k_m"] = arr_q4
    timings["gguf_q4_k_m"] = round(time.perf_counter() - t_q4, 2)
    np.save(a.out / "wikitest_loss_gguf_q4_k_m.npy", arr_q4, allow_pickle=False)
    print(f"WikiTest 32x512 [gguf_q4_k_m   ] ({timings['gguf_q4_k_m']:4.1f}s) | PPL={np.exp(arr_q4.mean()):.4f}", flush=True)

    def load_bf16_gpu(name: str) -> t.Tensor:
        with safe_open(str(bf16_index[name + ".weight"]), framework="pt", device="cpu") as f:
            return f.get_tensor(name + ".weight").float().to(device)

    t_bf = time.perf_counter()
    arr_bf = score_layerwise_gpu(test_panel, net, cfg, load_bf16_gpu, device)
    losses["bf16"] = arr_bf
    timings["bf16"] = round(time.perf_counter() - t_bf, 2)
    np.save(a.out / "wikitest_loss_bf16.npy", arr_bf, allow_pickle=False)
    print(f"WikiTest 32x512 [bf16          ] ({timings['bf16']:4.1f}s) | PPL={np.exp(arr_bf.mean()):.4f}", flush=True)

    # Summary + paired 32-doc 95% bootstrap CIs vs GGUF Q4_K_M and vs BF16
    q4_doc = arr_q4.mean(axis=1)
    bf_doc = arr_bf.mean(axis=1)
    summary = {}
    for k, arr in losses.items():
        d_m = arr.mean(axis=1)
        summary[k] = {
            "all511_nll": float(arr.mean()),
            "all511_ppl": float(np.exp(arr.mean())),
            "pos1_nll": float(arr[:, 1:].mean()),
            "pos1_ppl": float(np.exp(arr[:, 1:].mean())),
            "aligned_disk_bytes": tier_disk_bytes.get(k, gguf_bytes if k == "gguf_q4_k_m" else None),
            "disk_pct_vs_gguf_q4km": (
                round(100.0 * (tier_disk_bytes[k] - gguf_bytes) / gguf_bytes, 3)
                if k in tier_disk_bytes
                else 0.0 if k == "gguf_q4_k_m" else None
            ),
            "elapsed_s": timings[k],
            "vs_gguf_q4_k_m": bootstrap_delta_nll(d_m, q4_doc),
            "vs_bf16": bootstrap_delta_nll(d_m, bf_doc),
        }

    receipt = {
        "experiment": "G56_datafree_mse_knapsack_and_wikitext2_test_32x512",
        "device": prop.name,
        "sm": f"{prop.major}{prop.minor}",
        "used_before_mib": int(used_before_mib),
        "exclusive_gpu_verified": bool(exclusive_idle),
        "libharpq_sym_gemv_sha256": digest(a.so_path),
        "test_parquet_sha256": digest(a.test_parquet),
        "panel_ids_sha256": digest(a.out / "wikitest_512t_panel_ids.npy"),
        "n_docs": int(test_panel.shape[0]),
        "seq_len": int(test_panel.shape[1]),
        "total_targets": int(test_panel.shape[0] * (test_panel.shape[1] - 1)),
        "gguf_q4km_linear_bytes": gguf_bytes,
        "datafree_knapsack": {
            "p3_count": len(df_p3_set),
            "p2_count": len(order) - len(df_p3_set),
            "role_counts": role_counts,
            "aligned_disk_bytes": df_total_bytes,
            "disk_pct_vs_gguf_q4km": round(100.0 * (df_total_bytes - gguf_bytes) / gguf_bytes, 3),
            "selected_matrices": sorted(df_p3_set),
        },
        "results": summary,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (a.out / "receipt_g56.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    (a.out / "df_mse_scores.json").write_text(json.dumps(df_records, indent=2, sort_keys=True, allow_nan=False))
    print(f"G56 COMPLETE in {receipt['total_wall_s']}s!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--tok-dir", type=Path, required=True)
    p.add_argument("--pack-dir", type=Path, required=True)
    p.add_argument("--test-parquet", type=Path, required=True)
    p.add_argument("--test-text", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    run(p.parse_args())


if __name__ == "__main__":
    main()
