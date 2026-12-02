"""Audit the two-policy learned-middle timing experiment, including warmups."""
import numpy as np

from .paired_decode_clock import summarize


def assess(rows):
    if len(rows) != 10 or len({r["scope"] for r in rows}) != 1:
        raise ValueError("missing paired requests or mixed sessions")
    for i, r in enumerate(rows):
        static = r["arm"] == "static"
        if (r["arm"] not in ("harp", "static") or r["ordinal"] != i
                or r["policy"] != ("SQ3A0001" if static else "HQLAN001")
                or r["warm"] != (i < 2) or (i < 2 and (r["row"], static) != (4, i == 1))
                or len(r["steps"]) != 9 or r["common"] != 13934542848
                or not r["common"] <= r["peak"] <= 16 << 30):
            raise ValueError("wrong policy, residency or request order")
        for j, s in enumerate(r["steps"]):
            if (s["streams"] != ([448, 0, 0] if static else [0, 448, 448])
                    or s["step"] != j or type(s["ns"]) is not int or s["ns"] <= 0
                    or s["payload"] != (1568 if static else 1596) << 20
                    or s["kv"] != 262144*(16+j)
                    or not all(0 <= s[k] < .004 for k in ("lz_err", "target_err"))):
                raise ValueError("incorrect prefix reads, KV or reference mismatch")
    times = summarize(rows[2:])
    prompts = {a: [float(np.median([s["ns"] for s in r["steps"][1:]]))*1e-6
                   for r in rows[2:] if r["arm"] == a] for a in ("harp", "static")}
    wins = sum(h < s for h, s in zip(prompts["harp"], prompts["static"], strict=True))
    pct = times["harp_relative_pct"]
    return dict(timings=times, per_prompt_ms=prompts, prompt_wins=wins,
                latency_pass=wins >= 3 and pct["decode_median_ms"] < -5
                and max(pct["ttft_median_ms"], pct["decode_p95_ms"]) <= 0)
