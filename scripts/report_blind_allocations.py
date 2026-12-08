"""Independent pure-NumPy audit and decision reconciler for G37 blind 32-document evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from harpq.sensitivity_allocation import (
    DEFAULT_CAP,
    canonical_prices,
    compare_paired_documents,
    mask_summary,
)


def report(out_dir):
    r_path = out_dir / "receipt.json"
    r = json.loads(r_path.read_text())

    def arr(name):
        p = out_dir / (name + ".npy")
        if sha256(p.read_bytes()).hexdigest() != r["arrays"][name]:
            raise ValueError("hash mismatch: " + name)
        return np.load(p, allow_pickle=False)

    prices = canonical_prices(32, 14)
    base = arr("loss_g03_fixed")
    q4 = arr("loss_full_q4km")
    assert base.shape == (32, 63) and q4.shape == (32, 63)

    decision = {
        "receipt_sha256": sha256(r_path.read_bytes()).hexdigest(),
        "panel_seal": r["panel_seal"],
        "rule_sha256": r["rule_sha256"],
        "docs": 32,
        "targets": 2016,
        "arms": {},
        "vs_g03_fixed": {},
        "vs_full_q4km": {},
    }
    for name in ("g03_fixed", "opt_fisher", "opt_gnorm_down", "full_q4km"):
        loss = arr(f"loss_{name}")
        entry = {"mean_nll": float(loss.mean()), "ppl": float(np.exp(loss.mean()))}
        if name != "full_q4km":
            m = arr(f"mask_{name}")
            ms = mask_summary(m, prices, DEFAULT_CAP)
            assert ms["marginal_bytes"] <= DEFAULT_CAP
            entry.update(ms)
        decision["arms"][name] = entry
        if name != "g03_fixed":
            decision["vs_g03_fixed"][name] = compare_paired_documents(base, loss)
        if name != "full_q4km":
            decision["vs_full_q4km"][name] = compare_paired_documents(q4, loss)

    dec_path = out_dir / "decision.json"
    with dec_path.open("w") as f:
        print(json.dumps(decision, sort_keys=True, indent=2, allow_nan=False), file=f)

    print("=== G37 BLIND 32-DOCUMENT FULL-MISTRAL RESULT (2,016 targets) ===")
    print(f"{'arm':16s} {'E+O':>8s} {'bytes':>11s} {'NLL':>9s} {'PPL':>9s} {'dNLL_g03':>10s} {'relPPL%':>9s} {'CI95_dNLL':>22s} {'halves':>18s} {'wins':>6s} {'PASS':>5s} {'vs_Q4%':>8s}")
    for name in ("g03_fixed", "opt_fisher", "opt_gnorm_down", "full_q4km"):
        a = decision["arms"][name]
        eo = "FULL_Q4" if name == "full_q4km" else f"{a['even_count']}E+{a['odd_count']}O"
        byt = "-" if name == "full_q4km" else f"{a['marginal_bytes']:,}"
        if name == "g03_fixed":
            vs = decision["vs_full_q4km"][name]
            print(f"{name:16s} {eo:>8s} {byt:>11s} {a['mean_nll']:9.5f} {a['ppl']:9.4f} {'+0.00000':>10s} {'+0.00%':>9s} {'-':>22s} {'-':>18s} {'-':>6s} {'BASE':>5s} {100*vs['relative_ppl']:+7.2f}%")
        else:
            c = decision["vs_g03_fixed"][name]
            vs_q4_str = "+0.00%" if name == "full_q4km" else f"{100*decision['vs_full_q4km'][name]['relative_ppl']:+7.2f}%"
            ci = f"[{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}]"
            hlv = f"[{c['halves'][0]:+.4f},{c['halves'][1]:+.4f}]"
            ok = "YES" if c["confirmed"] else "NO"
            print(f"{name:16s} {eo:>8s} {byt:>11s} {a['mean_nll']:9.5f} {a['ppl']:9.4f} {c['delta_nll']:+10.5f} {100*c['relative_ppl']:+8.2f}% {ci:>22s} {hlv:>18s} {c['better_docs']:3d}/32 {ok:>5s} {vs_q4_str:>8s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    if not __debug__:
        raise RuntimeError("assertions required")
    report(ap.parse_args().out_dir)
