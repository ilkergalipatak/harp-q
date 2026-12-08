"""G41: Cross-architecture MoE proof on full 24-layer Granite-3.1-1B-A400M-Base (1,536 real experts).

Quantizes ALL 24 MoE layers x 32 experts x {input_linear (1024x1024), output_linear (1024x512)}
(= 1,207,959,552 real MoE expert weights, 92.4% of model parameters) through full bit-packing
and unpacking, keeping attention, routers, norms, and embeddings identical in FP32 across 7 arms:
  1. bf16_ref        : unquantized BF16 experts (16.000 bpw, 2,415.9 MB)
  2. legacy_p2       : legacy asymmetric {-2,-1,0,+1} HARP-Q p2 (4.250 bpw, 641.7 MB)
  3. rtn4_plain      : static symmetric group-128 RTN4 (4.125 bpw, 622.9 MB)
  4. rtn4_rht128     : static symmetric group-128 RTN4 + RHT-128 (4.125 bpw, 622.9 MB)
  5. sym_nest_rht_p2 : symmetric mid-riser nested 2+2+2+2 + RHT-128 p2 (4.125 bpw, 622.9 MB)
  6. sym_clip_rht_p2 : symmetric mid-riser clipped 2+2+2+2 + RHT-128 p2 (4.125 bpw, 622.9 MB)
  7. sym_nest_rht_p3 : symmetric mid-riser nested 2+2+2+2 + RHT-128 p3 (6.125 bpw, 924.8 MB)

Evaluates end-to-end 24-layer perplexity on 32 disjoint 64-token WikiText-2 validation articles
(2,016 targets) AND measures MoE top-8 router agreement against bf16_ref across all 24 layers.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch as t
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_forward, rht128_inverse
from harpq.integrity import sha256_file as digest
from harpq.quantization import dequantize_prefix, quantize_progressive
from harpq.sensitivity_allocation import compare_paired_documents
from harpq.symmetric_progressive import quantize_symmetric_progressive

VALID_PIN = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
ARMS = (
    "bf16_ref",
    "legacy_p2",
    "rtn4_plain",
    "rtn4_rht128",
    "sym_nest_rht_p2",
    "sym_clip_rht_p2",
    "sym_nest_rht_p3",
)


def symmetric_rtn4(w: np.ndarray, group_size: int = 128) -> np.ndarray:
    rows, cols = w.shape
    assert cols % group_size == 0
    g = w.reshape(rows, cols // group_size, group_size)
    max_abs = np.max(np.abs(g), axis=-1, keepdims=True)
    scale = (max_abs / 7.0).astype(np.float16).astype(np.float32)
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.rint(g / safe), -7, 7)
    return (q * scale).reshape(rows, cols).astype(np.float32)


def build_validation_panel(val_parquet: Path, tok, count: int = 32, seq_len: int = 64) -> np.ndarray:
    assert digest(val_parquet) == VALID_PIN
    texts = pq.read_table(val_parquet, columns=["text"])["text"].to_pylist()
    # Group paragraphs into articles by top-level heading " = Title = "
    articles = []
    cur = []
    for line in texts:
        s = line.strip()
        if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
            if cur:
                articles.append("\n\n".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        articles.append("\n\n".join(cur))

    windows = []
    seen = set()
    for art in articles:
        ids = tok.encode(art, add_special_tokens=False, truncation=False)
        if len(ids) >= seq_len:
            arr = np.asarray(ids[:seq_len], dtype=np.int64)
            h = sha256(arr.tobytes()).hexdigest()
            if h not in seen:
                seen.add(h)
                windows.append(arr)
                if len(windows) == count:
                    break
    assert len(windows) == count, f"only found {len(windows)} validation articles"
    return np.stack(windows)


def quantize_stacked_experts(w3d: np.ndarray, arm: str, seed: int) -> tuple[np.ndarray, int]:
    """Quantize (E, out, in) stacked experts; out=1024 is a multiple of 128 so zero tiles cross experts."""
    E, out_dim, in_dim = w3d.shape
    assert out_dim % 128 == 0 and in_dim % 128 == 0
    w2d = w3d.reshape(E * out_dim, in_dim).astype(np.float32)
    n_elem = w2d.size
    n_groups = n_elem // 128

    if arm == "bf16_ref":
        return w3d.astype(np.float32), n_elem * 2
    if arm == "legacy_p2":
        q = quantize_progressive(w2d, stage_count=2)
        pbytes = sum(len(s.packed_codes) + int(s.scales.nbytes) for s in q.stages)
        return dequantize_prefix(q, 2).reshape(E, out_dim, in_dim), pbytes
    if arm == "rtn4_plain":
        return symmetric_rtn4(w2d).reshape(E, out_dim, in_dim), n_elem // 2 + n_groups * 2
    if arm == "rtn4_rht128":
        w_rot = rht128_forward(w2d, seed=seed).astype(np.float32)
        q_rot = symmetric_rtn4(w_rot)
        rec = rht128_inverse(q_rot, in_dim, seed=seed).astype(np.float32)
        return rec.reshape(E, out_dim, in_dim), n_elem // 2 + n_groups * 2
    if arm == "sym_nest_rht_p2":
        q = quantize_symmetric_progressive(w2d, mode="nested", rotated=True, seed=seed, stage_count=2)
        return q.dequantize(2).reshape(E, out_dim, in_dim), q.prefix_payload_bytes(2)
    if arm == "sym_clip_rht_p2":
        q = quantize_symmetric_progressive(w2d, mode="clipped_nested", rotated=True, seed=seed, stage_count=2)
        return q.dequantize(2).reshape(E, out_dim, in_dim), q.prefix_payload_bytes(2)
    if arm == "sym_nest_rht_p3":
        q = quantize_symmetric_progressive(w2d, mode="nested", rotated=True, seed=seed, stage_count=3)
        return q.dequantize(3).reshape(E, out_dim, in_dim), q.prefix_payload_bytes(3)
    raise ValueError(arm)


def run(a):
    t0 = time.perf_counter()
    t.set_num_threads(a.threads)
    t.use_deterministic_algorithms(True)

    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True, trust_remote_code=False)
    ids = build_validation_panel(a.validation, tok, count=32, seq_len=64)
    assert ids.shape == (32, 64)
    panel_sha = sha256(ids.tobytes()).hexdigest()
    print(f"G41 Granite-3.1-1B-A400M panel: 32x64 (2,016 targets), ids_sha={panel_sha[:16]}...", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        a.model_dir, local_files_only=True, trust_remote_code=False, torch_dtype=t.float32
    )
    model.eval()
    assert len(model.model.layers) == 24

    # Snapshot original BF16->FP32 expert tensors once
    orig_experts = []
    for layer in model.model.layers:
        moe = layer.block_sparse_moe
        w_in = moe.input_linear.weight.detach().cpu().to(t.bfloat16).float().numpy().copy()
        w_out = moe.output_linear.weight.detach().cpu().to(t.bfloat16).float().numpy().copy()
        orig_experts.append((w_in, w_out))

    input_ids = t.from_numpy(ids[:, :-1].copy())
    labels = t.from_numpy(ids[:, 1:].copy())

    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "panel_ids.npy", ids, allow_pickle=False)

    losses = {}
    routes = {}
    expert_bytes = {}
    saved = {"panel_ids": digest(a.out / "panel_ids.npy")}

    for arm in ARMS:
        t_arm = time.perf_counter()
        total_b = 0
        for i, layer in enumerate(model.model.layers):
            w_in_orig, w_out_orig = orig_experts[i]
            w_in_q, b_in = quantize_stacked_experts(w_in_orig, arm, a.seed)
            w_out_q, b_out = quantize_stacked_experts(w_out_orig, arm, a.seed)
            total_b += b_in + b_out
            with t.no_grad():
                layer.block_sparse_moe.input_linear.weight.copy_(t.from_numpy(w_in_q))
                layer.block_sparse_moe.output_linear.weight.copy_(t.from_numpy(w_out_q))
        expert_bytes[arm] = total_b

        # Capture router top-8 indices at every layer via forward hook
        arm_routes = []
        handles = []
        for layer in model.model.layers:
            def _hook(_mod, _inp, out, store=arm_routes):
                # GraniteMoeTopKGating returns (index_sorted_experts, batch_index, batch_gates, expert_size, router_logits)
                logits = out[-1] if isinstance(out, tuple) else out
                top8 = t.topk(logits, k=8, dim=-1).indices.sort(dim=-1).values.cpu().numpy()
                store.append(top8)
            handles.append(layer.block_sparse_moe.router.register_forward_hook(_hook))

        with t.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits.double()
        for h in handles:
            h.remove()

        # Exact cross-entropy check
        nll = (logits.logsumexp(-1) - logits.gather(-1, labels[..., None])[..., 0]).cpu().numpy()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="none").reshape(32, 63).cpu().numpy()
        assert float(np.abs(nll - ce).max()) < 1e-10
        assert nll.shape == (32, 63) and np.isfinite(nll).all() and nll.min() >= 0

        losses[arm] = nll
        routes[arm] = np.stack(arm_routes, axis=0)  # (24, 32*63, 8)
        p = a.out / f"loss_{arm}.npy"
        np.save(p, nll, allow_pickle=False)
        saved[f"loss_{arm}"] = digest(p)
        print(
            f"G41 arm {arm:16s} [{time.perf_counter()-t_arm:5.1f}s] | bytes={total_b:,} | "
            f"all63 PPL={np.exp(nll.mean()):7.4f} | pos>=1 PPL={np.exp(nll[:,1:].mean()):7.4f}",
            flush=True,
        )

    # Compute full summaries + route fidelity vs bf16_ref
    total_weights = 24 * 32 * (1024 * 1024 + 1024 * 512)
    ref_r = routes["bf16_ref"]
    summary = {"all63": {}, "pos1": {}}
    for split, sl in (("all63", slice(None)), ("pos1", slice(1, None))):
        base_bf = losses["bf16_ref"][:, sl]
        base_rtn = losses["rtn4_plain"][:, sl]
        base_rr = losses["rtn4_rht128"][:, sl]
        base_leg = losses["legacy_p2"][:, sl]
        for arm in ARMS:
            arr = losses[arm][:, sl]
            vs_bf = compare_paired_documents(base_bf, arr)
            vs_rtn = compare_paired_documents(base_rtn, arr)
            vs_rr = compare_paired_documents(base_rr, arr)
            vs_leg = compare_paired_documents(base_leg, arr)
            # Token-layer exact top-8 set overlap (Jaccard/recall of 8 selected experts)
            cur_r = routes[arm]
            # Fast vectorized set intersection count per (layer, token)
            eq_exact = float(np.all(cur_r == ref_r, axis=-1).mean())
            overlap = float((cur_r[..., None] == ref_r[..., None, :]).any(axis=-1).mean())
            summary[split][arm] = {
                "expert_bytes": expert_bytes[arm],
                "expert_bpw": round(expert_bytes[arm] * 8.0 / total_weights, 4),
                "mean_nll": float(arr.mean()),
                "ppl": float(np.exp(arr.mean())),
                "vs_bf16_rel_ppl": vs_bf["relative_ppl"],
                "vs_bf16_ci95": vs_bf["ci95"],
                "vs_rtn4_rel_ppl": vs_rtn["relative_ppl"],
                "vs_rtn4_ci95": vs_rtn["ci95"],
                "vs_rtn4_wins": vs_rtn["better_docs"],
                "vs_rtn4_rht_rel_ppl": vs_rr["relative_ppl"],
                "vs_rtn4_rht_ci95": vs_rr["ci95"],
                "vs_rtn4_rht_wins": vs_rr["better_docs"],
                "vs_legacy_rel_ppl": vs_leg["relative_ppl"],
                "vs_legacy_ci95": vs_leg["ci95"],
                "route_top8_overlap": overlap,
                "route_top8_exact": eq_exact,
            }

    receipt = dict(
        model="Granite-3.1-1B-A400M-Base",
        layers=24,
        experts_per_layer=32,
        total_expert_weights=total_weights,
        validation_parquet_sha=VALID_PIN,
        panel_ids_sha=panel_sha,
        seed=a.seed,
        arrays=saved,
        summary=summary,
        device="cpu",
        threads=a.threads,
        torch=str(t.__version__),
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))

    for split in ("all63", "pos1"):
        print(f"\n=== G41 GRANITE-3.1-1B-A400M MoE (24 LAYERS x 32 EXPERTS) [{split}] ===")
        print(
            f"{'arm':16s} {'bpw':>6s} {'MB':>7s} {'PPL':>8s} {'vs_BF16%':>9s} "
            f"{'vs_RTN4%':>9s} {'CI95_vs_RTN4':>19s} {'vs_RTN+R%':>10s} {'CI95_vs_RTN+R':>19s} {'top8_ovlp':>9s}"
        )
        for arm in ARMS:
            r = summary[split][arm]
            ci1 = f"[{r['vs_rtn4_ci95'][0]:+.4f},{r['vs_rtn4_ci95'][1]:+.4f}]" if arm != "rtn4_plain" else "-"
            ci2 = f"[{r['vs_rtn4_rht_ci95'][0]:+.4f},{r['vs_rtn4_rht_ci95'][1]:+.4f}]" if arm != "rtn4_rht128" else "-"
            print(
                f"{arm:16s} {r['expert_bpw']:6.3f} {r['expert_bytes']/1e6:7.1f} {r['ppl']:8.4f} "
                f"{100*r['vs_bf16_rel_ppl']:+8.2f}% {100*r['vs_rtn4_rel_ppl']:+8.2f}% {ci1:>19s} "
                f"{100*r['vs_rtn4_rht_rel_ppl']:+9.2f}% {ci2:>19s} {100*r['route_top8_overlap']:8.2f}%"
            )
    print("\nG41 COMPLETE ->", a.out / "receipt.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    ap.add_argument("--threads", type=int, default=16)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
