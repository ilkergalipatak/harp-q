"""Audit full-vocabulary scores, compute path, cache sources, cgroups and paired clocks offline."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit_k_aux_memory import (
    GPU, OLD, bounded, check_scores, need, npfile, sha256_file, verify_admission,
)

CACHE = "45bf1002e21d726acfdeb14ed0a53736295e4883c7afcc0a2d4412a53cf0f9c8"
SECOND_ORACLE = "0293c05bdfbcd7238c1efce9b7cd05bbef968d127e7931c491dcc4d636916b84"


def validate_step(step, old, arm, first, kernel):
    keys = ("traffic", "sources", "occupied", "count", "input", "token", "kv")
    need(all(step[k] == old[k] for k in keys), "different projection traffic, placement, input or result")
    names = [t[0] for t in old["traffic"]]
    fused = arm == "fused" and not first
    s = step["scope"]
    need(s["kernel"] == kernel and s["fused"] == (names if fused else [])
         and s["dense"] == ([] if fused else names), "different projection compute path")
    file, h2d = (sum(t[i] for t in step["traffic"]) for i in (2, 3))
    other = step["io"][1] - step["io"][0] - file
    need(other >= 0 and step["ns"] > 0, "under-reported kernel reads or invalid clock")
    return [file, h2d, other]


def audit(root, cache, prior, kernel):
    old = bounded(cache/"audit.json", CACHE)
    oracle = bounded(prior/"common.json", OLD)
    ref2 = bounded(cache/"reference/run.json", SECOND_ORACLE)
    refs = [np.stack([npfile(prior/f"common-{i}.npy", t["raw"])[1] for i,t in enumerate(oracle["steps"])]),
            npfile(cache/"reference/scores.npy", ref2["scores"])]
    cases, clocks, score_hashes, scopes, events = {}, {}, {}, set(), []
    for rep in range(2):
        for g in ((2, 4) if rep == 0 else (4, 2)):
            for row in (0, 1):
                old_key = f"r{rep}-g{g}-p{row}-x800"
                prev = bounded(cache/"out"/old_key/"run.json", old["cases"][old_key]["raw"])
                q = npfile(cache/"out"/old_key/"scores.npy", prev["scores"])
                for arm in (("dense","fused") if (rep+row)%2 == 0 else ("fused","dense")):
                    key = f"r{rep}-g{g}-p{row}-x{arm}"
                    events.extend(["START "+key, "DONE "+key])
                    d = root/"out"/key
                    r = json.loads((d/"run.json").read_bytes())
                    verify_admission(GPU, r["idle"])
                    need(all(r[k] == prev[k] for k in ("mode","seal","cert","gpu","cal","gib","row",
                             "extra","empty","slots","storage","aux","rows")), "changed experiment")
                    need(r["pid"] > 0 and r["scope"].endswith(".scope") and r["scope"] not in scopes
                         and r["setup_ns"] > 0, "invalid process boundary")
                    scopes.add(r["scope"])
                    scores = npfile(d/"scores.npy", r["scores"])
                    independent = check_scores(scores, refs[row])
                    paired = check_scores(scores, q)
                    need((arm != "dense" or r["scores"] == prev["scores"]) and
                         r["scores"] == score_hashes.setdefault((row,arm), r["scores"]),
                         "changed old scores or unstable new scores")
                    need(len(r["steps"]) == 4 and scores.shape == (4,32000), "incomplete request")
                    need(np.array_equal(scores.argmax(1), [s["token"] for s in r["steps"]]), "unbound scores")
                    bills = [validate_step(s,b,arm,i==0,kernel)
                             for i,(s,b) in enumerate(zip(r["steps"],prev["steps"],strict=True))]
                    env = [r["initial"], *(s["scope"] for s in r["steps"])]
                    need(all(s["limit"] == g*2**30 and s["peak"] <= s["limit"] and s["swap"] == 0
                             and s["events"]["oom"] == 0 and s["events"]["oom_kill"] == 0 for s in env),
                         "hard host budget not met")
                    times = [s["ns"]/1e6 for s in r["steps"]]
                    clocks[g,row,rep,arm] = times
                    cases[key] = dict(raw=sha256_file(d/"run.json"),bill=bills,host_peak=env[-1]["peak"],
                                      limit_events=env[-1]["events"]["max"],torch_peak=r["final"][1],
                                      first_ms=times[0],warm_ms=times[1:],setup_ms=r["setup_ns"]/1e6,
                                      max_abs=independent["max_abs"],paired_max_abs=paired["max_abs"])
    need((root/"pairs.log").read_text().splitlines() == events, "incomplete or reordered series")
    result = {}
    for g in (2,4):
        summary = {}
        for arm in ("dense","fused"):
            sample = np.array([clocks[g,row,rep,arm] for rep in (0,1) for row in (0,1)])
            warm = sample[:,1:].ravel()
            summary[arm] = dict(mean_ms=float(warm.mean()), p50_ms=float(np.median(warm)),
                                p95_ms=float(np.quantile(warm,.95)), first_ms=float(sample[:,0].mean()))
        pairs = [1-sum(clocks[g,row,rep,"fused"][1:])/sum(clocks[g,row,rep,"dense"][1:])
                 for rep in (0,1) for row in (0,1)]
        gain = 1-summary["fused"]["mean_ms"]/summary["dense"]["mean_ms"]
        result[g] = dict(**summary,pairs=pairs,gain=gain,passed=min(pairs)>0 and gain>=.1)
    return dict(summary=result, cases=cases, kernel=kernel, cache=CACHE,
                warm_io_exact=all(not any(x[2] for x in v["bill"][1:]) for v in cases.values()),
                timing_signal=all(s["passed"] for s in result.values()),total_vram_gate=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root","cache","prior"):
        p.add_argument(name, type=Path)
    p.add_argument("kernel", help="SHA-256 of the compiled shared library used by all workers")
    a = p.parse_args()
    print(json.dumps(audit(a.root,a.cache,a.prior,a.kernel), sort_keys=True, allow_nan=False))
