"""Frozen equal-payload Granite stripe policy; no current inputs or BF16 target required."""
import numpy as np


def pick(energy, side):
    e=np.asarray(energy,dtype=np.float64)
    if side not in (0,1) or e.shape!=(8,) or not np.isfinite(e).all() or (e<0).any():
        raise ValueError("invalid stripe energy")
    if side==0:
        ids=np.argsort(-(e[:4]+e[4:]),kind="stable")[:2]
        ids=np.r_[ids,ids+4]
    else:
        ids=np.argsort(-e,kind="stable")[:4]
    return tuple(sorted(map(int,ids)))


def rows_for(arm,rank,choice):
    if arm not in ("A","B","C") or rank not in range(8):raise ValueError("invalid route")
    if arm=="B" and rank<2:return tuple(range(8))
    if arm=="C" and rank<4:return tuple(choice)
    return ()


def runs(ids):
    ids=list(ids)
    if ids!=sorted(set(ids)) or any(i not in range(8) for i in ids):raise ValueError("invalid stripe list")
    ranges=[]
    for i in ids:
        if ranges and sum(ranges[-1])==i:
            lo,n=ranges[-1];ranges[-1]=(lo,n+1)
        else:ranges.append((i,1))
    return ranges
