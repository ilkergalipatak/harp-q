"""Packed host allocations in one miss step; no device or file operations."""
from math import isfinite


def materializations(copy_tail):
    if type(copy_tail)!=bool:raise ValueError('expected terminal materialization flag')
    return tuple(size for layer in range(32) for _ in range(14)
                 for size in ((2621440,1114112,983040) if copy_tail and not layer%2 else (2621440,1114112)))


def control_delta(rows):
    if len(rows)!=4 or any(len(v)!=2 or any(not isfinite(x) or x<=0 for x in v) for v in rows):
        raise ValueError('expected two rows per default/fixed/fixed/default scope')
    paired=[[x-y for x,y in zip(rows[f],rows[d],strict=True)] for f,d in ((1,0),(2,3))]
    return dict(paired_s=paired,all_slower=all(x>0 for v in paired for x in v))
