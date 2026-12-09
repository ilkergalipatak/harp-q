"""G71 Scientific Probe: Model-Agnostic Dense-to-Pseudo-MoE Neuron Sparsity on DeepSeek-R1-70B (70.6B).

Measures on REAL 80-layer DeepSeek-R1-Distill-Llama-70B (held-out WikiText-2 TEST, 127 targets,
strictly disjoint from 128-token WikiText-2 VALID calibration):
  1. Exact 4-bit p2 baseline PPL (100% dense MLP).
  2. HARP-Q 2-bit gate_s0 scout vs 4-bit gate_p2 oracle scout (per-neuron Top-K).
  3. Unpermuted 128-neuron stripes vs Hot-Sorted 128-neuron stripes vs Co-Activation-Clustered
     128-neuron Pseudo-MoE stripes (exact weight permutation P W_gate, P W_up, W_down P^T —
     ZERO retraining, ZERO extra bytes, exact RHT-128 block alignment!).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from run_g68_giant_30b_moe_small_pc import decode_ids, encode_greedy_pieces, load_gguf_vocab


def load_text_tokens(path: Path, t2i: dict[str, int], n_tokens: int, offset_chars: int = 0) -> list[int]:
    txt = path.read_text(encoding="utf-8", errors="ignore")[offset_chars : offset_chars + 4000]
    # Clean WikiText headers
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("=")]
    body = " ".join(lines)
    ids = [128000] + encode_greedy_pieces(body, t2i)
    return ids[:n_tokens]


@torch.no_grad()
def build_permutations_gpu(act_path: Path, n_layers: int, n_tok: int, inter: int,
                           out_hot: Path, out_coact: Path) -> dict:
    """Build exact [L, I] int32 neuron permutations on GPU from dumped [L, T, I] fp16 |SiLU(gate_s0)|."""
    t0 = time.perf_counter()
    raw = np.memmap(act_path, dtype=np.float16, mode="r", shape=(n_layers, n_tok, inter))
    n_stripes = inter // 128
    perm_hot = np.empty((n_layers, inter), dtype=np.int32)
    perm_coact = np.empty((n_layers, inter), dtype=np.int32)

    # Measure stripe-energy concentration stats (top-35% stripes energy capture) on calibration
    cap_unperm, cap_hot, cap_coact = [], [], []
    k35 = int(round(n_stripes * 0.35))

    for l in range(n_layers):
        # [T, I] -> [I, T] on GPU
        a = torch.from_numpy(np.array(raw[l], dtype=np.float32)).cuda().T  # [I, T]
        e2 = (a * a).sum(dim=1)  # [I] total L2 energy per neuron

        # 1. Hot-to-Cold energy sort
        idx_hot = torch.argsort(e2, descending=True)
        perm_hot[l] = idx_hot.cpu().numpy().astype(np.int32)

        # 2. Fast GPU Spherical K-Means (K = 224 centroids) on energy-weighted co-activation profiles
        norm_a = a / (torch.sqrt(e2).unsqueeze(1) + 1e-6)  # [I, T] unit vectors
        # Deterministic stratified seeds from energy-sorted neurons (even spacing across power-law!)
        seed_pos = torch.linspace(0, inter - 1, n_stripes, device="cuda").long()
        centroids = norm_a[idx_hot[seed_pos]].clone()  # [K, T]
        for _ in range(12):
            # [I, K] cosine similarity
            sim = norm_a @ centroids.T
            assign = torch.argmax(sim, dim=1)  # [I]
            # Weighted centroid update
            w_a = norm_a * torch.sqrt(e2 + 1e-8).unsqueeze(1)
            new_c = torch.zeros_like(centroids)
            new_c.index_add_(0, assign, w_a)
            norms = torch.norm(new_c, dim=1, keepdim=True)
            empty = (norms.squeeze(1) < 1e-8)
            if empty.any():
                new_c[empty] = centroids[empty]
                norms = torch.norm(new_c, dim=1, keepdim=True)
            centroids = new_c / (norms + 1e-8)

        # Order centroids via greedy nearest-neighbor tour so adjacent overflow stripes stay co-active!
        c_sim = centroids @ centroids.T  # [K, K]
        visited = torch.zeros(n_stripes, dtype=torch.bool, device="cuda")
        # Start from highest-energy cluster
        c_energy = torch.zeros(n_stripes, device="cuda")
        c_energy.index_add_(0, assign, e2)
        cur = int(torch.argmax(c_energy).item())
        order = [cur]
        visited[cur] = True
        for _ in range(n_stripes - 1):
            row = c_sim[cur].masked_fill(visited, -1e9)
            nxt = int(torch.argmax(row).item())
            order.append(nxt)
            visited[nxt] = True
            cur = nxt
        inv_rank = torch.empty(n_stripes, dtype=torch.long, device="cuda")
        inv_rank[torch.tensor(order, device="cuda")] = torch.arange(n_stripes, device="cuda")

        # Sort neurons by (tour_rank, -energy) -> slice into exact 128-neuron stripes!
        # Encode sort key: rank * 1e6 - normalized_energy
        e_norm = e2 / (e2.max() + 1e-8)
        key = inv_rank[assign].double() * 2.0 - e_norm.double()
        idx_coact = torch.argsort(key)
        perm_coact[l] = idx_coact.cpu().numpy().astype(np.int32)

        # Compute calibration energy capture at 35% stripes (diagnostic)
        # a_t2: [T, I] squared activation
        a2 = (a * a).T  # [T, I]
        tot_e = a2.sum(dim=1) + 1e-12
        for arr_list, p_idx in [(cap_unperm, None), (cap_hot, idx_hot), (cap_coact, idx_coact)]:
            x2 = a2 if p_idx is None else a2[:, p_idx]
            st_e = x2.view(n_tok, n_stripes, 128).sum(dim=2)  # [T, 224]
            top_e = torch.topk(st_e, k35, dim=1).values.sum(dim=1)
            arr_list.append(float((top_e / tot_e).mean().item()))

    out_hot.write_bytes(perm_hot.tobytes())
    out_coact.write_bytes(perm_coact.tobytes())
    dt = time.perf_counter() - t0
    stats = {
        "clustering_wall_s": round(dt, 2),
        "cal_top35pct_energy_capture_unperm": round(float(np.mean(cap_unperm)), 4),
        "cal_top35pct_energy_capture_hot_sort": round(float(np.mean(cap_hot)), 4),
        "cal_top35pct_energy_capture_coact_cluster": round(float(np.mean(cap_coact)), 4),
    }
    print(f"Built [80, 28672] permutations in {dt:.2f}s: {stats}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--wiki-valid", type=Path, required=True)
    ap.add_argument("--wiki-test", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    toks, t2i = load_gguf_vocab(args.gguf)
    cal_ids = load_text_tokens(args.wiki_valid, t2i, 128, offset_chars=500)
    test_ids = load_text_tokens(args.wiki_test, t2i, 128, offset_chars=500)
    print(f"Cal  preview ({len(cal_ids)} tok): {decode_ids(cal_ids[1:25], toks)!r}", flush=True)
    print(f"Test preview ({len(test_ids)} tok): {decode_ids(test_ids[1:25], toks)!r}", flush=True)

    act_bin = args.out_dir / "cal_gate_s0_act.bin"
    perm_hot = args.out_dir / "perm_hot.bin"
    perm_coact = args.out_dir / "perm_coact.bin"

    # 1. Single 14s calibration pass to dump 2-bit gate_s0 |SiLU| activations
    print("\n=== [1/3] Calibration dump (128 WikiValid tokens, 1 O_DIRECT pass) ===", flush=True)
    subprocess.run([
        str(args.bin), "--pack-dir", str(args.pack), "--prefix", "2", "--resident-layers", "0",
        "--eval-ppl-ids", ",".join(map(str, cal_ids)),
        "--dump-gate-act", str(act_bin),
        "--gen-tokens", "0", "--warmup-tokens", "0",
    ], check=True)

    # 2. Build hot-sort and co-activation-clustered 128-neuron Pseudo-MoE permutations on GPU
    print("\n=== [2/3] Building model-agnostic neuron permutations on GPU ===", flush=True)
    c_stats = build_permutations_gpu(act_bin, 80, len(cal_ids) - 1, 28672, perm_hot, perm_coact)
    act_bin.unlink(missing_ok=True)  # free 587 MB temp dump

    # 3. Held-out WikiText-2 TEST PPL sweep across scout modes & keep fractions!
    print("\n=== [3/3] Held-Out WikiText-2 TEST (127 targets) Sparsity Quality Curve ===", flush=True)
    test_csv = ",".join(map(str, test_ids))
    configs = [
        ("dense_p2_100",       "none",              1.00, None),
        ("neuron_p2_50",       "neuron_p2",         0.50, None),
        ("neuron_p2_35",       "neuron_p2",         0.35, None),
        ("neuron_s0_50",       "neuron_s0",         0.50, None),
        ("neuron_s0_35",       "neuron_s0",         0.35, None),
        ("neuron_s0_25",       "neuron_s0",         0.25, None),
        ("stripe128_unp_50",   "stripe128_s0",      0.50, None),
        ("stripe128_unp_35",   "stripe128_s0",      0.35, None),
        ("stripe128_hot_50",   "stripe128_perm_s0", 0.50, perm_hot),
        ("stripe128_hot_35",   "stripe128_perm_s0", 0.35, perm_hot),
        ("stripe128_hot_25",   "stripe128_perm_s0", 0.25, perm_hot),
        ("stripe128_coact_50", "stripe128_perm_s0", 0.50, perm_coact),
        ("stripe128_coact_35", "stripe128_perm_s0", 0.35, perm_coact),
        ("stripe128_coact_25", "stripe128_perm_s0", 0.25, perm_coact),
        ("stripe128_coact_20", "stripe128_perm_s0", 0.20, perm_coact),
    ]
    results = {}
    for name, mode, frac, pfile in configs:
        oj = args.out_dir / f"probe_{name}.json"
        cmd = [
            str(args.bin), "--pack-dir", str(args.pack), "--prefix", "2", "--resident-layers", "0",
            "--eval-ppl-ids", test_csv,
            "--mlp-scout-mode", mode, "--mlp-keep-frac", f"{frac:.2f}",
            "--gen-tokens", "0", "--warmup-tokens", "0",
            "--out-json", str(oj),
        ]
        if pfile is not None:
            cmd += ["--perm-file", str(pfile)]
        subprocess.run(cmd, check=True)
        d = json.loads(oj.read_text())
        results[name] = {
            "scout_mode": mode,
            "keep_frac": frac,
            "eval_ppl": d["eval_ppl"],
            "eval_mean_nll": d["eval_ppl_mean_nll"],
        }

    base_ppl = results["dense_p2_100"]["eval_ppl"]
    print("\n=== SUMMARY: HELD-OUT WIKITEXT-2 TEST PPL ON DEEPSEEK-R1-70B (70.6B) ===", flush=True)
    for k, v in results.items():
        dp = (v["eval_ppl"] / base_ppl - 1.0) * 100.0
        print(f"  {k:20s}: PPL = {v['eval_ppl']:8.4f} ({dp:+6.2f}% vs dense p2)", flush=True)

    summary = {"clustering_stats": c_stats, "heldout_wikitext_test_127t": results}
    (args.out_dir / "probe_g71_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {args.out_dir / 'probe_g71_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
