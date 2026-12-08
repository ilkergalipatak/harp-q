"""Independent pure-NumPy reconciler for G35 down_proj swap probe and G36 448-group audit."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from harpq.down_swap_probe import evaluate_signal

SIGNALS = (
    "raw_sse",
    "down_sse",
    "down_rel_sse",
    "resid_delta_norm2",
    "mlp_proj",
    "skip_proj",
    "grad_dot",
)


def report(g35_dir, g34_dir):
    r = json.loads((g35_dir / "receipt.json").read_text())

    def load_pinned(folder, name, expected):
        p = folder / (name + ".npy")
        if sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"hash mismatch for {p}")
        return np.load(p, allow_pickle=False)

    cases = load_pinned(g34_dir, "cases", r["g34_cases"])
    g34_sse = load_pinned(g34_dir, "sse", r["g34_sse"])
    g34_all_nll = load_pinned(g34_dir, "all_nll", r["g34_all_nll"])
    dnll = (g34_all_nll[1:] - g34_all_nll[:1]).transpose(0, 2, 1)  # (73, 63, 16)
    assert cases.shape == (73, 3) and dnll.shape == (73, 63, 16)

    loaded = {"raw_sse": g34_sse}
    for name in SIGNALS[1:]:
        loaded[name] = load_pinned(g35_dir, name, r["arrays"][name])

    summary = {"parity": r["parity"], "device": r["device"], "signals": {}}
    slices = {
        "all": (np.ones(73, bool), slice(None)),
        "layer_1": (cases[:, 0] == 1, slice(None)),
        "layer_13": (cases[:, 0] == 13, slice(None)),
        "pos_ge_1": (np.ones(73, bool), slice(1, None)),
        "layer_1_pos_ge_1": (cases[:, 0] == 1, slice(1, None)),
        "layer_13_pos_ge_1": (cases[:, 0] == 13, slice(1, None)),
    }
    rows = []
    for sig_name in SIGNALS:
        arr = loaded[sig_name]
        summary["signals"][sig_name] = {}
        for sl_name, (cmask, pslice) in slices.items():
            ev = evaluate_signal(arr[cmask, pslice, :], dnll[cmask, pslice, :])
            summary["signals"][sig_name][sl_name] = ev
            rows.append({"signal": sig_name, "slice": sl_name, **ev})

    with (g35_dir / "down_signals.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (g35_dir / "summary.json").open("w") as f:
        print(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False), file=f)

    # Compact console table for "all" and "pos_ge_1"
    for sl in ("all", "layer_1", "layer_13", "layer_1_pos_ge_1"):
        print(f"\n=== Slice: {sl} ===")
        print(f"{'signal':18s} {'pred<0':>7s} {'opp%':>7s} {'signAcc':>8s} {'AUROC':>7s} {'r_tok':>8s} {'r_case':>8s}")
        for sig_name in SIGNALS:
            ev = summary["signals"][sig_name][sl]
            fmt = lambda v, p=4: "   None" if v is None else f"{v:{p}f}"
            opp = "   None" if ev["opposite_rate"] is None else f"{100*ev['opposite_rate']:6.2f}%"
            acc = "    None" if ev["decisive_sign_accuracy"] is None else f"{100*ev['decisive_sign_accuracy']:7.2f}%"
            auc = "   None" if ev["decisive_auroc"] is None else f"{ev['decisive_auroc']:7.4f}"
            rt = "    None" if ev["pearson_token"] is None else f"{ev['pearson_token']:+8.4f}"
            rc = "    None" if ev["pearson_case_mean"] is None else f"{ev['pearson_case_mean']:+8.4f}"
            print(f"{sig_name:18s} {ev['pred_better']:7d} {opp:>7s} {acc:>8s} {auc:>7s} {rt:>8s} {rc:>8s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("g35_dir", type=Path)
    ap.add_argument("g34_dir", type=Path)
    if not __debug__:
        raise RuntimeError("assertions required")
    args = ap.parse_args()
    report(args.g35_dir, args.g34_dir)
