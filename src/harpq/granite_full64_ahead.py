"""Frozen 64-position validation/clock roster, separate from language panels."""
import numpy as np
from .granite_read_ahead import compare


def cohort(panel,extended):
    warm,scored=panel["warmups"],panel["prompts"]
    rows=warm+scored
    if (len(warm)!=2 or len(scored)!=16 or any(len(r)!=16 for r in rows) or
            len(set(map(tuple,rows)))!=18):raise ValueError("invalid or repeated 16-ID prompt")
    if extended is False:indices=[2,3]
    elif extended is True:indices=[0,1,*range(4,12)]
    elif extended=="confirmation":indices=[0,1,2,3,*range(12,18)]
    else:raise ValueError("unknown 64-position roster")
    return indices,[rows[i] for i in indices]


def clock_metrics(periods,budget):
    result=compare(periods,budget,steps=48)
    times=np.asarray(periods,dtype="f8")
    ends=times[[0,3]].mean(axis=(0,2));middle=times[[1,2]].mean(axis=(0,2))
    serial,ahead=(ends,middle) if budget=="tight" else (middle,ends)
    idx=np.random.default_rng(620458).integers(0,8,size=(5000,8))
    result["cluster_upper95"]=float(np.quantile(ahead[idx].sum(1)/serial[idx].sum(1),.95))
    result["steps_per_period"]=384
    return result


def thirds(periods,budget):
    x=np.asarray(periods);primary=compare(x,budget,steps=48)
    bins=[compare(part,budget,steps=16) for part in np.split(x,3,axis=-1)]
    if not np.allclose(np.mean([t["mean_ms"] for t in bins],axis=0),primary["mean_ms"],rtol=1e-12,atol=0):
        raise ValueError("position strata do not reconstruct the primary arm means")
    return dict(bins=bins,n_per_arm_per_bin=2*8*16,
                consistent=all(max(r["adjacent_ratios"])<1 and r["p95_ratio"]<1 for r in bins))
