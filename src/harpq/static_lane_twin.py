"""Exact-weight static comparator for the fixed even-terminal policy."""
import re
import numpy as np
from .equal_cache_clock import PAIR_BILLS, assess_identical

TWIN_BILLS = {"paired": PAIR_BILLS["paired"], "twin": (1596, 398, 210, 50)}
TWIN_ORDERS = (("paired", "twin"), ("twin", "paired"))


def assess_twin(records):
    for r in records:
        expected = ["common.pack", "coupled.pack" if r["arm"]=="paired" else "twin.pack"]
        if r.get("opened") != expected:
            raise ValueError("missing or mixed projection source")
    return assess_identical(records, TWIN_BILLS, TWIN_ORDERS, "paired", "twin")


def static_twin(native, middle, claimed):
    for bank in (native, middle, claimed):
        if len(bank) != 32 or any(len(row) != 2 or any(
                not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h)
                for h in row) for row in bank):
            raise ValueError("expected 32 pairs of gate/up SHA-256 values")
    if any(claimed[i] != (middle if i%2 else native)[i] for i in range(32)):
        raise ValueError("static twin differs from resident full-model weights")
    return 64


def fixed_groups():
    """A constructive, exact 210 MiB placement; widths and quotas never use token histories."""
    seen = [0, 0]
    for layer in range(32):
        kind = layer%2
        for group in range(14):
            n = 8*(589824 if not kind else 327680+139264)
            yield layer, group, n, seen[kind] < (34, 16)[kind]
            seen[kind] += 1


def directory():
    entries = []
    pos = cache = 0
    for _, _, n, hit in fixed_groups():
        entries.append((pos, n, cache if hit else None))
        pos += n
        if hit:
            cache += n
    return entries


def live_bill(arm, step):
    """Transition bytes/calls, forward bytes/calls, active packed bytes."""
    if arm not in TWIN_BILLS or type(step) is not int or not 0 <= step <= 8:
        raise ValueError("unknown arm or live-trace step")
    high = 3 <= step <= 6
    m, calls, fill, fc = TWIN_BILLS[arm]
    if not high and arm == "twin":
        m, calls = 1806, 448
    return ((fill if step == 3 else 0)<<20, fc if step == 3 else 0,
            m<<20, calls, (210 if high else 0)<<20)


def first_use_bill(arm, step, *, constant_high=False):
    """Expected direct I/O. The first high forward fills its cache within the read path."""
    _, _, low_bytes, low_calls, held = live_bill(arm, step)
    first = 0 if constant_high else 3
    if step == first:
        return 0, 0, 1806<<20, (672 if arm=="paired" else 448), 210<<20
    if constant_high:
        return live_bill(arm, 4)
    return 0, 0, low_bytes, low_calls, held


def ephemeral_bill(arm, step):
    bill = first_use_bill(arm,step)
    if bill[-1]==0 and arm=="paired":
        return 0,0,1806<<20,672,0
    return bill


def constant_equivalence(candidate, baseline):
    if any(candidate[k]!=baseline[k] for k in ("arm","block")) or len(candidate["rows"])!=3:
        raise ValueError("unmatched constant-high trial")
    for r,b in zip(candidate["rows"],baseline["rows"],strict=True):
        if r["row"]!=b["row"] or r["warm"]!=b["warm"] or len(r["steps"])!=9:
            raise ValueError("unmatched constant-high history")
        for s,t in zip(r["steps"],b["steps"],strict=True):
            if s[0]!=t[0] or len(s[11:13])!=2 or s[11:13]!=t[11:13]:
                raise ValueError("nonresident high failed to reproduce constant-high scores/KV")
    return 27


def assess_live(records, *, panel="bulk"):
    if panel not in ("bulk","repeat","constant","fresh","ephemeral"):
        raise ValueError("unknown live panel")
    order = [(b,a) for b,arms in enumerate(TWIN_ORDERS) for a in arms]
    if [(r["block"],r["arm"]) for r in records] != order or len({r["scope"] for r in records}) != 4:
        raise ValueError("incomplete or unbalanced live trial")
    signatures, methods = {}, {}
    for rec in records:
        a,b = rec["arm"],rec["block"]
        events = dict(l.split() for l in rec["events"].splitlines())
        if (rec.get("panel","bulk") != panel or rec["common"] != 13934542848 or rec["initial"] != [0,0] or rec["cold"] != 0
                or not 0 < rec["host"] <= 4<<30 or not 0 < rec["device"] <= 16<<30
                or events.get("oom") != "0" or events.get("oom_kill") != "0" or len(rec["rows"]) != 3):
            raise ValueError("invalid memory or initial admission")
        m = methods.setdefault(a,dict(request=[],decode=[],buy=[],drop=[]))
        for i,(r,row) in enumerate(zip(rec["rows"],(4,2*b,2*b+1),strict=True)):
            if r["row"] != row+(16 if panel=="fresh" else 0) or r["warm"] != (not i) or len(r["steps"]) != 9:
                raise ValueError("unmatched live history")
            prev = 0
            times = []
            for j,s in enumerate(r["steps"]):
                st,ns,transition,buy,n,p,c,guest,old,held,kv,logit,cache,alloc,reserved = s
                bill = live_bill(a,j) if panel=="bulk" else first_use_bill(a,j,constant_high=panel=="constant")
                if panel=="ephemeral":
                    bill = ephemeral_bill(a,j)
                if (st != j or not 0 < transition < ns or old != prev or kv != 262144*(16+j)
                        or (buy,n,p,c,held) != bill or (i and guest != buy+p)
                        or not rec["common"]+held+kv <= alloc <= reserved <= rec["device"]
                        or any(not re.fullmatch("[0-9a-f]{64}",v) for v in (logit,cache))):
                    raise ValueError("incorrect forward, memory or transition receipt")
                key = (b,i,j)
                if signatures.setdefault(key,(logit,cache)) != (logit,cache):
                    raise ValueError("mixed-history score or KV mismatch")
                prev = held
                times.append(ns/1e6)
            if i:
                m["request"].append(sum(times))
                m["decode"].extend(times[1:])
                m["buy"].append(r["steps"][0 if panel=="constant" else 3][2]/1e6)
                if panel!="constant":
                    m["drop"].append(r["steps"][7][2]/1e6)
    summary = {a:dict(requests=m["request"],request_ms=float(np.median(m["request"])),
                      median_ms=float(np.median(m["decode"])),p95_ms=float(np.quantile(m["decode"],.95)),
                      buy_ms=float(np.median(m["buy"])),drop_ms=float(np.median(m["drop"])) if m["drop"] else None)
               for a,m in methods.items()}
    comparisons = {}
    for a,other in (("paired","twin"),("twin","paired")):
        x,y = summary[a],summary[other]
        wins = sum(i<j for i,j in zip(x["requests"],y["requests"],strict=True))
        d = 100*(x["request_ms"]/y["request_ms"]-1)
        comparisons[a] = dict(delta_pct=d,wins=wins,passed=d < -5 and wins>=3 and x["p95_ms"]<=y["p95_ms"])
    return dict(methods=summary,comparisons=comparisons,matches=len(signatures))
