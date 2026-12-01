"""Verify the primary result again before reporting per-prompt/cgroup diagnostics."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_granite_ahead import audit
from audit_granite_pair import read, require
from harpq.granite_ahead_robustness import summarize
from harpq.granite_phases import rows
from run_granite_ahead import EXE, jobs


def report(ctx, d, pin):
    final = read(d / "final.json", pin)
    require(final == audit(ctx, d, final["ledger"], final["qualification"], pilot_pin=final.get("pilot")),
            "primary replay")
    times = {b: [] for b in EXE}
    pressure = {}
    for budget, arm, period in jobs(True):
        tag = f"{budget}/{period}-{arm}"
        path = d / tag
        r = read(path / "period.json", final["workers"][tag]["period"])
        events = dict(line.split() for line in r["events"].splitlines())
        pressure[tag] = {"host_peak": r["peak"], "memory_max_events": int(events["max"])}
        log = (path / "native.log").read_text().splitlines()
        times[budget].append(np.array(rows(log, "GNCACHE", 4))[:, 3].reshape(10, 32)[2:, 16:])
    return {"primary": pin, "pressure": pressure,
            "budgets": {b: summarize(t, b) for b, t in times.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("context", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("final_pin")
    a = p.parse_args()
    print(json.dumps(report(a.context, a.study, a.final_pin), sort_keys=True, allow_nan=False))
