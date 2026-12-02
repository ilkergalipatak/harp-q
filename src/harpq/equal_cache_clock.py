"""Accounting and decision rule for the matched 210 MiB Mistral clock."""
import numpy as np

MIB = 1 << 20
CAP = 210*MIB
ORDERS = (("resident", "three", "four"), ("four", "three", "resident"))
# Per-forward MiB/direct calls; fresh-cache fill MiB/direct calls.
BILLS = {"resident": (1596, 896, 1008, 672), "three": (1358, 388, 210, 60),
         "four": (1806, 402, 210, 47)}


def split_extent(start, size, cap=CAP):
    if start < 0 or size <= 0 or cap < 0:
        raise ValueError("invalid physical extent")
    return (cap-start, start+size-cap) if start < cap < start+size else (size,)


def assess(records):
    order = [(b, a) for b, arms in enumerate(ORDERS) for a in arms]
    if ([(r["block"], r["arm"]) for r in records] != order
            or len({r["scope"] for r in records}) != 6):
        raise ValueError("wrong order, shared process, or missing arm")
    data = {a: dict(fill=[], first=[], prompt=[], decode=[]) for a in BILLS}
    for rec in records:
        a, b = rec["arm"], rec["block"]
        mb, calls, fill, fcalls = BILLS[a]
        ev = dict(line.split() for line in rec["events"].splitlines())
        if (ev.get("oom") != "0" or ev.get("oom_kill") != "0" or rec["common"] != 13934542848
                or not 0 < rec["host"] <= 4 << 30 or not rec["common"]+CAP <= rec["device"] <= 16 << 30
                or rec["cold"] != [fill*MIB, fcalls, CAP] or not 0 < rec["fill_ns"]
                or len(rec["rows"]) != 3):
            raise ValueError("incorrect cold charge, common model, or memory admission")
        data[a]["fill"].append(rec["fill_ns"]/1e6)
        for j, (r, row) in enumerate(zip(rec["rows"], (4, 2*b, 2*b+1), strict=True)):
            if (r["row"] != row or r["cold"] != (j == 0) or len(r["steps"]) != 9
                    or (j and r["first"] is not None)):
                raise ValueError("request not matched")
            t = []
            for k, s in enumerate(r["steps"]):
                if (len(s) != 8 or s[0] != k or type(s[1]) is not int or s[1] <= 0
                        or s[2] != mb*MIB or (j and s[3] != s[2]) or s[4] != calls
                        or s[5] != 262144*(16+k) or not all(0 <= e < .004 for e in s[6:])):
                    raise ValueError("direct reads, clock, KV or score mismatch")
                t.append(s[1]/1e6)
            if j == 0:
                if r["first"] < rec["fill_ns"]+r["steps"][0][1]:
                    raise ValueError("cold first token excludes work")
                data[a]["first"].append(r["first"]/1e6)
            else:
                data[a]["prompt"].append(t[0])
                data[a]["decode"].append(t[1:])
    stats = {a: dict(fill_ms=v["fill"], first_ms=v["first"], ttft_ms=float(np.median(v["prompt"])),
                     decode_ms=float(np.median(v["decode"])), p95_ms=float(np.quantile(v["decode"], .95)),
                     per_prompt=np.median(v["decode"], axis=1).tolist()) for a, v in data.items()}
    comparisons = {}
    h = stats["resident"]
    for a in ("three", "four"):
        s = stats[a]
        wins = sum(x < y for x, y in zip(h["per_prompt"], s["per_prompt"], strict=True))
        pct = 100*(h["decode_ms"]/s["decode_ms"]-1)
        comparisons[a] = {"delta_pct": pct, "prompt_wins": wins,
                          "pass": pct < -5 and h["p95_ms"] <= s["p95_ms"]
                          and h["ttft_ms"] <= s["ttft_ms"] and wins >= 3}
    return dict(methods=stats, comparisons=comparisons)
