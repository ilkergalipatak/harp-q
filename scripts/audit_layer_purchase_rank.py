"""Recompute the layer-value result in place from the small WSL evidence archive."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_ffn_floor import scope
from harpq.integrity import sha256_file
from harpq.layer_purchase_rank import check_reads, singleton_gate

LEDGER = Path(__file__).resolve().parents[1] / "docs/evidence/mistral-layer-purchase-rank.sha256"


def audit(root):
    for line in LEDGER.read_text().splitlines():
        pin, name = line.split("  ")
        if sha256_file(root / name) != pin:
            raise ValueError(f"changed evidence: {name}")
    def read(name):
        return json.loads((root/name).read_text())
    def load(name):
        return np.load(root/name, allow_pickle=False)
    panel, plan, decision = [read(n+".json") for n in ("panel","plan","decision")]
    scoped = [read(n) for n in ("scan/scan.json","joint/native.json","external/result.json")]
    for r in scoped:
        scope(r)
    if (len(set(r["scope"] for r in scoped)) != 3 or scoped[0]["arms"] != ["base","full",*range(32)] or
            plan["inputs"] != panel["inputs"] or scoped[2]["inputs"] != plan["inputs"] or
            plan["fit"] != sha256_file(root/"scan/scan.fit.npy") or
            decision["plan"] != sha256_file(root/"plan.json") or
            decision["held"] != sha256_file(root/"scan/scan.held.npy")):
        raise ValueError("scope, panel, freeze or arm order mismatch")
    fit, held = [load("scan/scan."+k+".npy") for k in ("fit","held")]
    s = singleton_gate(fit, held)
    if (any(s[k] != plan[k] for k in ("top","bottom")) or s["pass"] != decision["passed"]):
        raise ValueError("fit or decision drift")
    effect = s["top_minus_bottom_nats"]
    np.testing.assert_allclose([s["rho"],effect["mean"],effect["lower"],*effect["halves"]],
                               [decision["rho"],decision["mean"],decision["lower"],*decision["halves"]], atol=1e-12,rtol=0)
    counts = np.count_nonzero(np.fromfile(root/"plan.u8", dtype="u1").reshape(32,112), axis=1)
    for name in ("scan/scan.reads","joint/verify.reads"):
        check_reads(read(name), list(range(32)), counts)
    native = load("joint/native.npy")
    if native.shape != (3,64):
        raise ValueError("wrong native replay shape")
    for j, data in enumerate((fit,held)):
        np.testing.assert_allclose(native[:,j::2], data[[0,1,9]], atol=1e-7, rtol=0)
    raw = read("external/raw-check.json")
    if raw["points"] != 64*47 or not 0 <= raw["max_abs"] < 1e-12:
        raise ValueError("native Q4 raw logits disagree with compact losses")
    q4 = load("external/row_nll.npy")
    if q4.shape != (64,) or not np.isfinite(q4).all():
        raise ValueError("invalid external reference")
    delta = held[:2] - q4[None,1::2]
    draws = np.random.default_rng(620732).integers(32,size=(10000,32))
    upper = np.quantile(delta[:,draws].mean(axis=2), .95, axis=1)
    price = read("endpoint-price.json")
    if not (price["roles"] == 7168 and price["slack"] == 0 and
            price["mandatory"] + price["paired_child"]*price["pair_capacity"] == price["payload_cap"] and
            price["mandatory"] + price["optional"] == price["source_bytes"] ==
            price["payload_cap"] + price["extra_disk_payload"]):
        raise ValueError("unreconciled endpoint price")
    return dict(singleton=s, held_ppl={"external":float(np.exp(q4[1::2].mean())),
                "base":float(np.exp(held[0].mean())), "full":float(np.exp(held[1].mean()))},
                relative_pct_base_full=(100*np.expm1(delta.mean(axis=1))).tolist(),
                upper95_pct_base_full=(100*np.expm1(upper)).tolist(), exact_endpoint_price=price)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    print(json.dumps(audit(parser.parse_args().evidence), indent=2, sort_keys=True))
