"""Independent Mac/Linux reconciler for G42 Mistral-7B ALL-224-linear full-model results."""
import argparse
import json
from pathlib import Path

import numpy as np

from harpq.integrity import sha256_file as digest
from harpq.sensitivity_allocation import compare_paired_documents

ARMS = (
    "full_bf16",
    "full_q4km",
    "sym_nest_rht_p2",
    "sym_clip_rht_p2",
    "sym_nest_rht_q4tier",
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()

    out = args.out_dir
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["linear_matrices"] == 224
    assert receipt["gguf_q4k_linear_count"] + receipt["gguf_q6k_linear_count"] == 224

    for k, expected in receipt["arrays"].items():
        fname = "panel_ids.npy" if k == "panel_ids" else f"{k}.npy"
        assert digest(out / fname) == expected, f"hash mismatch {fname}"

    losses = {arm: np.load(out / f"loss_{arm}.npy", allow_pickle=False) for arm in ARMS}
    for arm, arr in losses.items():
        assert arr.shape == (32, 63) and np.isfinite(arr).all() and arr.min() >= 0

    for split, sl in (("all63", slice(None)), ("pos1", slice(1, None))):
        base_bf = losses["full_bf16"][:, sl]
        base_q4 = losses["full_q4km"][:, sl]
        print(f"\n=== G42 INDEPENDENT RECONCILIATION [{split}] ===")
        print(f"{'arm':20s} {'bpw':>6s} {'MB':>8s} {'dBytes':>7s} {'PPL':>8s} {'vs_BF16%':>9s} {'vs_Q4%':>8s} {'CI95_vs_Q4':>19s} {'wQ4':>6s}")
        for arm in ARMS:
            arr = losses[arm][:, sl]
            vs_bf = compare_paired_documents(base_bf, arr)
            vs_q4 = compare_paired_documents(base_q4, arr)
            rec = receipt["summary"][split][arm]
            assert abs(float(arr.mean()) - rec["mean_nll"]) < 1e-12
            assert abs(vs_q4["delta_nll"] - rec["vs_q4_dnll"]) < 1e-12
            assert abs(vs_q4["relative_ppl"] - rec["vs_q4_rel_ppl"]) < 1e-12
            assert abs(vs_bf["relative_ppl"] - rec["vs_bf16_rel_ppl"]) < 1e-12
            assert vs_q4["better_docs"] == rec["vs_q4_wins"]
            ci = f"[{vs_q4['ci95'][0]:+.4f},{vs_q4['ci95'][1]:+.4f}]" if arm != "full_q4km" else "-"
            print(
                f"{arm:20s} {rec['linear_bpw']:6.3f} {rec['linear_bytes']/1e6:8.1f} {rec['vs_q4_bytes_pct']:+6.2f}% "
                f"{rec['ppl']:8.4f} {100*vs_bf['relative_ppl']:+8.2f}% {100*vs_q4['relative_ppl']:+7.2f}% {ci:>19s} {vs_q4['better_docs']:>2d}/32"
            )
    print("\nG42_MAC_RECONCILIATION=EXACT_MATCH")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
