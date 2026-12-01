"""Descriptive smaller-ahead vs larger-serial crossover; cross-cap order is confounded."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_granite_ahead import audit
from audit_granite_pair import read, require
from harpq.granite_ahead_robustness import crossover
from harpq.granite_phases import rows
from run_granite_ahead import jobs


def compare_caps(ctx, d, pin):
    final = read(d / "final.json", pin)
    require(final == audit(ctx, d, final["ledger"], final["qualification"], pilot_pin=final.get("pilot")),
            "primary result did not replay")
    times, hosts, devices, traffic = ([[], []] for _ in range(4))
    identities = set()
    for budget, arm, period in jobs(True):
        if (budget, arm) not in (("tight", "ahead"), ("wide", "serial")):
            continue
        j = int(budget == "wide")
        tag = f"{budget}/{period}-{arm}"
        w = final["workers"][tag]
        r = read(d / tag / "period.json", w["period"])
        identities.add(tuple(r[k] for k in ("prompt_sha", "history_sha", "scores", "routes")))
        log = (d / tag / "native.log").read_text().splitlines()
        times[j].append(np.array(rows(log, "GNCACHE", 4))[:, 3].reshape(10, 32)[2:, 16:])
        hosts[j].append(w["host_peak"])
        devices[j].append(w["tracked_gpu"])
        traffic[j].append(tuple(w["decode"]))
    require(len(identities) == 1 and all(len(set(t)) == 1 for t in traffic),
            "cross-cap outputs or repeated traffic differ")
    result = crossover(*times, *hosts, *devices)
    return dict(result, source=pin, file_bytes=[t[0][1] for t in traffic],
                h2d_bytes=[t[0][2] for t in traffic], cross_cap_order_balanced=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("context", type=Path); p.add_argument("study", type=Path); p.add_argument("final_pin")
    a = p.parse_args()
    print(json.dumps(compare_caps(a.context, a.study, a.final_pin), sort_keys=True, allow_nan=False))
