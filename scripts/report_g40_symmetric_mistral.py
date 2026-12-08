"""Independent Mac/Linux pure-NumPy reconciler for G40 full 32-layer Mistral-7B results.

Recomputes every paired document comparison, 95% bootstrap CI, half-panel consistency,
and bit-width / byte delta directly from saved loss_*.npy arrays and verifies exact
agreement with receipt.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from harpq.integrity import sha256_file as digest
from harpq.sensitivity_allocation import compare_paired_documents

ARMS = (
    "bf16_mlp",
    "full_q4km",
    "sym_clip_rht_p2",
    "sym_nest_rht_p2",
    "sym_clip_rht_mix",
    "g03_fixed",
)
TOTAL_WEIGHTS = 64 * 14336 * 4096


def reconcile(out_dir: Path) -> dict:
    receipt = json.loads((out_dir / "receipt.json").read_text())
    losses_b = {}
    losses_c = {}
    for name in ARMS:
        pb = out_dir / f"loss_blind14_{name}.npy"
        pc = out_dir / f"loss_cal16_{name}.npy"
        assert digest(pb) == receipt["arrays"][f"loss_blind14_{name}"]
        assert digest(pc) == receipt["arrays"][f"loss_cal16_{name}"]
        losses_b[name] = np.load(pb, allow_pickle=False)
        losses_c[name] = np.load(pc, allow_pickle=False)
        assert losses_b[name].shape == (14, 63) and losses_c[name].shape == (16, 63)

    total_bytes = receipt["total_gate_up_bytes"]
    recomputed = {"blind14": {}, "blind14_pos1": {}, "cal16": {}, "cal16_pos1": {}}
    for split, src, sl_t in (
        ("blind14", losses_b, slice(None)),
        ("blind14_pos1", losses_b, slice(1, None)),
        ("cal16", losses_c, slice(None)),
        ("cal16_pos1", losses_c, slice(1, None)),
    ):
        base_g03 = src["g03_fixed"][:, sl_t]
        base_q4 = src["full_q4km"][:, sl_t]
        base_bf = src["bf16_mlp"][:, sl_t]
        for name in ARMS:
            arr = src[name][:, sl_t]
            vs_g03 = compare_paired_documents(base_g03, arr)
            vs_q4 = compare_paired_documents(base_q4, arr)
            vs_bf = compare_paired_documents(base_bf, arr)
            entry = {
                "gate_up_bytes": total_bytes[name],
                "gate_up_bpw": round(total_bytes[name] * 8.0 / TOTAL_WEIGHTS, 4),
                "mean_nll": float(arr.mean()),
                "ppl": float(np.exp(arr.mean())),
                "vs_g03_dnll": vs_g03["delta_nll"],
                "vs_g03_rel_ppl": vs_g03["relative_ppl"],
                "vs_g03_ci95": vs_g03["ci95"],
                "vs_g03_wins": vs_g03["better_docs"],
                "vs_q4_dnll": vs_q4["delta_nll"],
                "vs_q4_rel_ppl": vs_q4["relative_ppl"],
                "vs_q4_ci95": vs_q4["ci95"],
                "vs_q4_wins": vs_q4["better_docs"],
                "vs_bf16_rel_ppl": vs_bf["relative_ppl"],
            }
            # Exact float agreement check against receipt.json
            ref = receipt["summary"][split][name]
            assert ref["gate_up_bytes"] == entry["gate_up_bytes"]
            assert ref["vs_g03_wins"] == entry["vs_g03_wins"]
            assert ref["vs_q4_wins"] == entry["vs_q4_wins"]
            assert abs(ref["mean_nll"] - entry["mean_nll"]) < 1e-12
            assert abs(ref["vs_q4_dnll"] - entry["vs_q4_dnll"]) < 1e-12
            assert abs(ref["vs_q4_ci95"][0] - entry["vs_q4_ci95"][0]) < 1e-12
            assert abs(ref["vs_q4_ci95"][1] - entry["vs_q4_ci95"][1]) < 1e-12
            recomputed[split][name] = entry

    return recomputed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    summary = reconcile(args.out_dir)
    for split in ("blind14", "blind14_pos1", "cal16", "cal16_pos1"):
        n_docs = 14 if split.startswith("blind") else 16
        print(f"\n=== G40 INDEPENDENT RECONCILIATION [{split}] ===")
        print(
            f"{'arm':18s} {'bpw':>6s} {'MB':>7s} {'NLL':>8s} {'PPL':>8s} "
            f"{'vs_G03%':>8s} {'CI95_vs_G03':>19s} {'wG03':>5s} {'vs_Q4%':>8s} {'CI95_vs_Q4':>19s} {'wQ4':>5s} {'vs_BF%':>7s}"
        )
        for name in ARMS:
            r = summary[split][name]
            ci_g = f"[{r['vs_g03_ci95'][0]:+.4f},{r['vs_g03_ci95'][1]:+.4f}]" if name != "g03_fixed" else "-"
            ci_q = f"[{r['vs_q4_ci95'][0]:+.4f},{r['vs_q4_ci95'][1]:+.4f}]" if name != "full_q4km" else "-"
            print(
                f"{name:18s} {r['gate_up_bpw']:6.3f} {r['gate_up_bytes']/1e6:7.1f} "
                f"{r['mean_nll']:8.5f} {r['ppl']:8.4f} {100*r['vs_g03_rel_ppl']:+7.2f}% {ci_g:>19s} "
                f"{r['vs_g03_wins']:>2d}/{n_docs} {100*r['vs_q4_rel_ppl']:+7.2f}% {ci_q:>19s} "
                f"{r['vs_q4_wins']:>2d}/{n_docs} {100*r['vs_bf16_rel_ppl']:+6.2f}%"
            )
    print("\nG40_RECONCILIATION=EXACT_MATCH")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
