"""Read the sealed real catalogs. Price each cache transition without running CUDA."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

from gate_frontier import best_flat
from online_middle_lease import GRANTS, savings_range
from physical_gate_index import parse_index

SPLIT = "d7dfddcf424315deab74b6c5c93864b8e502cbb5066a2548ea21ff9653b3762d"
SEEK = "ed3069401c68640a8855986c88ef6f596540f5f81093591abd06c8a9615b5a02"
PLAN = "74dd715a90b38d03c70cf2e288520ab240a900fb59e05438b8e39465ad67b54c"
COMMON = 597491712
COLD_EXTRA = 2071461888 - COMMON


def checked(path, pin):
    raw = Path(path).read_bytes()
    assert sha256(raw).hexdigest() == pin
    return json.loads(raw)


def catalog(arm):
    meta = checked("banks.json", SPLIT)["split"] if arm == "split" else checked("seek-bank.json", SEEK)
    sizes = {int(n.split(".")[0]): v[0] for n, v in meta["files"].items() if n.endswith(".pack")}
    raw = (Path(arm) / "index.bin").read_bytes()
    assert sha256(raw).hexdigest() == meta["index"]
    return len(raw), parse_index(raw, sizes)


def demand(arm, group, high, hit, fixed):
    if arm == "seekable":
        return () if hit else (0, 1) if high and not fixed else (0,)
    even = group // 14 % 2 == 0
    return (0,) + ((1,) if even or high or fixed else ()) + ((2,) if even and (high or fixed) and not hit else ())


def price():
    fixed = set(checked("../budget.json", PLAN)["dual"]["group_ids"])
    assert len(fixed) == 217
    slots, costs = {}, {}
    for arm in ("split", "seekable"):
        idx, ix = catalog(arm)
        def native_whole(k):
            return 4718592 if k // 14 % 2 == 0 else 3735552
        even = sorted((k for k in range(448) if k // 14 % 2 == 0), key=lambda k: (-ix[k, 2][1], k)) if arm == "split" else []
        rows = [(k, native_whole(k), sum(ix[k,s][1] for s in demand(arm,k,True,False,k in fixed)))
                for k in range(448)] if arm == "seekable" else []
        slots[arm] = {c: sorted(even[:(c << 20)//983040]) if arm == "split" else best_flat(rows, c << 20)[2] for c in GRANTS}
        if arm == "seekable":
            meta = checked("seek-bank.json", SEEK)
            assert slots[arm][210] == checked("seek-quote.json", meta["quote"])["slots"]
        costs[arm] = {}
        for prev, cur in product(GRANTS, repeat=2):
            hits = set(slots[arm][prev]) & set(slots[arm][cur])
            extents = [ix[k,s][1] for k in range(448) for s in demand(arm,k,bool(cur),k in hits,k in fixed)]
            costs[arm][prev,cur] = idx + sum(extents) + COMMON
    previous = (0,0,0,210,210,210,210,0,0)
    old = {arm:COLD_EXTRA+sum(prices[p,c] for p,c in zip((0,)+previous,previous))
           for arm,prices in costs.items()}
    assert old == {"split":21023739904, "seekable":21049212928}
    prices = {k:(v, costs["seekable"][k]) for k,v in costs["split"].items()}
    low,high = savings_range(prices, GRANTS, 10, COLD_EXTRA)
    # A whole sum ratio is a positive-denominator weighted mean; equal cold overhead
    # lies between the two bounds when these bracket zero.
    edge = [1-Fraction(a,b) for a,b in prices.values()] + [Fraction(0)]
    return dict(slots=slots,edges={f"{p}/{c}":v for (p,c),v in prices.items()},old=old,
                ten_call_savings=[float(low),float(high)],sequences=3**10,
                any_length_bounds=[float(min(edge)),float(max(edge))])


if __name__ == "__main__":
    if not __debug__: raise RuntimeError("checks required")
    print(json.dumps(price(),sort_keys=True,allow_nan=False))
