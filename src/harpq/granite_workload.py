"""Prospective corpus sampling without inspecting the model or its routing."""
import numpy as np


def history_exclusions(raw):
    rows=[list(map(int,line.split())) for line in raw.splitlines()]
    if len(rows)!=10 or any(len(row)!=32 or min(row)<0 or max(row)>=49152 for row in rows):
        raise ValueError('expected ten complete prior Granite histories')
    return rows


def choose(ids,excluded,specials,count=16,*,width=4,seed=620419):
    if count<=0 or width<4 or len(ids)<width*count:raise ValueError("insufficient strata")
    used={tuple(r[i:i+4]) for r in excluded for i in range(len(r)-3)}
    rng=np.random.default_rng(seed);starts=[];rows=[]
    for j in range(count):
        lo,hi=len(ids)*j//count,len(ids)*(j+1)//count
        for offset in rng.permutation(hi-lo-width+1):
            s=lo+int(offset);row=tuple(ids[s:s+width])
            grams={row[i:i+4] for i in range(width-3)}
            if used.isdisjoint(grams) and not specials.intersection(row):
                starts.append(s);rows.append(list(row));used.update(grams);break
        else:raise ValueError("empty eligible stratum")
    return starts,rows


def traffic_panel(bills):
    x=np.asarray(bills)
    if x.shape!=(3,16,2) or x.dtype.kind not in "iu" or x.min()<=0:raise ValueError("incomplete bills")
    totals=x.sum(axis=1);wins=int(((x[1]<x[0]) & (x[1]<x[2])).all(axis=1).sum())
    return dict(prompt_wins=wins,totals=totals.tolist(),
                **{"pass":bool(wins>=12 and np.all(totals[1]<np.minimum(totals[0],totals[2])))})


def clock_panel(ns,*,decode_steps=3):
    x=np.asarray(ns)
    if decode_steps not in (3,16) or x.shape!=(4,16,decode_steps) or x.dtype.kind not in "iu" or x.min()<=0:raise ValueError("incomplete panel clock")
    a=x[[1,2]].astype("f8")/1e6;b=x[[0,3]].astype("f8")/1e6
    am,bm=a.mean(axis=(0,2)),b.mean(axis=(0,2))
    sampled=np.random.default_rng(620420).integers(0,16,(5000,16))
    upper=float(np.quantile(am[sampled].mean(1)/bm[sampled].mean(1),.95))
    wins=int((am<bm).sum());mean=float(a.mean()/b.mean())
    p95=float(np.quantile(a,.95)/np.quantile(b,.95))
    def stats(v):
        return dict(mean_ms=float(v.mean()),p95_ms=float(np.quantile(v,.95)),period_means_ms=v.mean(axis=(1,2)).tolist())
    return dict(zero=stats(b),frequency=stats(a),mean_ratio=mean,p95_ratio=p95,upper_ratio=upper,prompt_wins=wins,
                prompt_mean_ratios=(am/bm).tolist(),
                intervals_per_arm=32*decode_steps,prompts=16,**{"pass":mean<=.90 and p95<=.90 and wins>=12 and upper<1})
