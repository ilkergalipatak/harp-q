"""Matched direct-read clock. Only the physical fetch strategy changes."""
from itertools import permutations
import numpy as np

MODES=("serial","parallel","whole")
ORDERS=tuple(permutations(MODES))


def spans(ids):
    if not len(ids) or ids[0]<0 or ids[-1]>=3584 or any(b<=a for a,b in zip(ids,ids[1:])):
        raise ValueError("expected sorted unique page ids")
    out=[];start=0
    for end in range(1,len(ids)+1):
        if end==len(ids) or ids[end]!=ids[end-1]+1:
            out.append((start,end,int(ids[start])));start=end
    return out


def optimal_gap_bound(ids,allowance):
    """Every bridged gap saves exactly one extent. Smallest gaps are optimal."""
    if allowance<0:raise ValueError("negative read amplification allowance")
    ext=spans(ids)
    gaps=sorted(b[2]-(a[2]+a[1]-a[0]) for a,b in zip(ext,ext[1:]))
    spent=0;count=len(ext)
    for gap in gaps:
        if spent+gap>allowance:break
        spent+=gap;count-=1
    return count,spent


def analyze(rows):
    if len(rows)!=16*6*3:raise ValueError("incomplete balanced replay")
    report={}
    for panel in ("wiki","play"):
        cases={k:[] for k in MODES}
        for pos in range(8):
            digs=set();counts=set()
            for rep,order in enumerate(ORDERS):
                for i,k in enumerate(order):
                    j=((pos*2+(panel=="play"))*6+rep)*3+i
                    r=rows[j]
                    if ((r["panel"],r["pos"],r["rep"],r["mode"])!=(panel,pos,rep,k)
                            or r["bytes"]!=(14680064 if k=="whole" else 3784704) or
                            not 0<r["io_ns"]<=r["time_ns"] or not 1<=r["calls"]<=924 or
                            (k=="whole" and r["calls"]!=1)):
                        raise ValueError("invalid replay clock")
                    if k!="whole":counts.add(r["calls"])
                    digs.add(r["sha"]);cases[k].append(r["time_ns"])
            if len(digs)!=1 or len(counts)!=1:raise ValueError("unequal verified output or I/O")
        med={k:float(np.median(ns)/1e6) for k,ns in cases.items()}
        report[panel]=dict(median_ms=med,p95_ms={k:float(np.percentile(ns,95)/1e6) for k,ns in cases.items()},
                           passed=med["parallel"]<=.8*med["serial"] and med["parallel"]<=1.05*med["whole"])
    return report
