"""Check all warm/measured stage receipts, then compare matched decode positions."""
import argparse
import json
from pathlib import Path

import numpy as np

from granite_read_floor import MANIFEST, PERIODS, REFERENCE, pinned
from harpq.granite_read_floor import validate_token
from harpq.integrity import sha256_file

CLOCK = "63299ae77a7dfa21539f058891989e62bfd6858bd5a1a7392dfe54600995fb4a"


def audit(root, reference, clock, pins):
    obs = pinned(reference, REFERENCE)["witness"]
    engines = pinned(clock, CLOCK)["cells"]
    times = {1: [], 8: []}
    files = set()
    bills = np.zeros((2, 7, 2), dtype=np.int64)
    worker = sha256_file(Path(__file__).with_name("granite_read_floor.py"))
    for i, (qd, pin) in enumerate(zip(PERIODS, pins, strict=True)):
        r = pinned(root/f"p{i}/result.json", pin)
        if (r["period"], r["qd"], r["host_cap"], r["source"], r["trace"], r["manifest"]) != (
                i, qd, 6 << 30, worker, REFERENCE, MANIFEST):
            raise ValueError("wrong worker/envelope")
        records = np.asarray(r["records"])
        if records.shape != (5, 2, 7, 3) or not np.issubdtype(records.dtype, np.integer):
            raise ValueError("missing or invalid durations/counters")
        for rep, pair in enumerate(r["records"]):
            for q, steps in enumerate(pair):
                for t, token in enumerate(steps):
                    rows = []
                    for l, layer in enumerate(obs[q]["io"]):
                        for k, part in enumerate(layer):
                            rows.extend(part[t])
                            for e, d, tier, _n, _h in part[t]:
                                for s in range(0 if tier == "disk" else 3, d):
                                    files.add((l, k, e, s))
                    validate_token(token, rows)
                    bills[q, t] = token[1:]
        if r["unique"] != len(files):
            raise ValueError("preverified file count")
        times[qd].append(records[1:, :, 4:, 0]/1e6)
    cells = []
    for q in range(2):
        cell = {}
        for qd in times:
            t = np.asarray(times[qd])[:, :, q, :]
            mean = float(t.mean())
            cell[str(qd)] = dict(n=t.size, mean_ms=mean, p95_ms=float(np.quantile(t,.95)),
                                 period_means=t.mean((1,2)).tolist(),
                                 over_external=mean/engines[q]["external"]["mean_ms"],
                                 over_harp=mean/engines[q]["harp"]["mean_ms"])
        cell["parallel_over_serial"] = cell["8"]["mean_ms"]/cell["1"]["mean_ms"]
        cell["mean_opens"], cell["mean_file_bytes"] = bills[q,4:].mean(axis=0).tolist()
        cells.append(cell)
    return dict(cells=cells, unique=len(files), checked_tokens=4*5*2*7,
                clock=CLOCK, reference=REFERENCE, source=worker, pins=pins)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "clock"):
        p.add_argument(key, type=Path)
    p.add_argument("pins", nargs=4)
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.reference, a.clock, a.pins), sort_keys=True, allow_nan=False))
