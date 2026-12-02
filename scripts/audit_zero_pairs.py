"""Replay the predeclared HQZERO01 decision without weights, CUDA, or token text."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_ffn_floor import scope
from harpq.integrity import sha256_file
from harpq.up_importance import _compare
from harpq.zero_pairs import allocate, bill

LEDGER = Path(__file__).resolve().parents[1] / "docs/evidence/mistral-zero-pairs.sha256"


def audit(root):
    for line in LEDGER.read_text().splitlines():
        digest, name = line.split("  ")
        if sha256_file(root / name) != digest:
            raise ValueError(f"changed evidence: {name}")
    def read(name):
        return json.loads((root / name).read_text())
    train, held = (np.load(root / f"{part}.npy", allow_pickle=False) for part in ("train", "held"))
    mask = np.stack([allocate(grid, 112) for grid in train])
    if train.shape != (32, 4, 112) or held.shape != train.shape or mask.tobytes() != (root / "plan.u8").read_bytes():
        raise ValueError("frozen placement not reproduced")
    one = np.where(train[:, 2] < train[:, 1], 2, 1)
    select = lambda m: np.take_along_axis(held, m[:, None, :], axis=1).sum(dtype="f8")
    scores = dict(funded=select(mask), shift=select(np.roll(mask, 56, axis=1)), one=select(one))
    bank, back = read("bank/manifest.json"), read("readback.json")
    for key, val in scores.items():
        np.testing.assert_allclose(val, back["held"][key], rtol=1e-13)
    if (bank["choice"] != sha256_file(root/"plan.u8") or back["roles"] != 7168
            or back["manifest"] != sha256_file(root/"bank/manifest.json")):
        raise ValueError("bank not bound to the frozen placement")
    for name, raw in bank["files"].items():
        if raw[0] != back["stats"][name][0]:
            raise ValueError("bank size mismatch")
    costs = np.array([bill(i, 2048) for i in range(4)])
    for arm in ("one", "full", "base"):
        plan = one if arm == "one" else mask
        reads = read(f"{arm}/requests.json")
        expected = costs[plan].sum(axis=1).cumsum(axis=0)
        count = (plan != 0).sum(axis=1)
        if arm == "base":
            expected[:, 1] = 0
            count = np.zeros(32, dtype=int)
        np.testing.assert_array_equal(reads["rows"], np.column_stack((expected, count)))
        if reads["mode"] != arm or reads["child_visible"] != (arm != "base"):
            raise ValueError("wrong file view")
    data = read("language.json")
    for tag in ("train", "held"):
        receipt = read(f"{tag}.npy.json")
        scope(receipt)
        if receipt["pin"] != sha256_file(root/f"{tag}.npy"):
            raise ValueError("fit or held grid changed")
    for r in data["arms"].values():
        scope(r)
    if (data["arms"]["one"]["output"] != "bcf727c274baed7bb136dc5fdcefeee6000e3c44ee605af461a5cacfebac2863"
            or data["arms"]["q4"]["output"] != "24c89547d63dc64220650713314e11b44c8207634450a056cc1d3e2c4707a213"):
        raise ValueError("unchanged model failed to replay")
    out = _compare(data["rows"], [(a,b) for a,b in
                   (("full","one"),("full","flat"),("full","external"),("base","full"))])
    def worst(tag):
        v = out["full_vs_" + tag]
        return max(v["upper95_pct"], *v["halves"])
    return dict(quality=out, advance=max(worst("one"),worst("flat")) < 0 and worst("external") <= 1,
                logical_bytes=sum(v[0] for v in back["stats"].values()),
                held_sse=scores, mask_counts=np.bincount(mask.ravel(), minlength=4).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, sort_keys=True))
