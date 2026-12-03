"""Exact per-position noncausal ceiling; run from the original frozen purchase directory."""
import json
import os
from pathlib import Path
import numpy as np
from middle_budget import alloc
from screen_paid_quota import checked, digest, inputs


def screen(q):
    # inputs authenticates the original policy, rate, and the full error/energy arrays.
    _,_,cost=inputs()
    fit=checked(q/"fit.json","4c7478f52d2a16120d11583338e0d437c088b172be99f110adc3c563e1e35bf5")
    if digest(q/"fixed.npy")!=fit["pins"]["fixed"]:raise ValueError("changed static mask")
    fixed=np.load(q/"fixed.npy",allow_pickle=False)
    err=np.load("errors.npy",mmap_mode="r",allow_pickle=False)[:,1024:].transpose(1,0,2)
    cap=fit["fixed_price"]; price=cost.ravel()
    if err.shape!=(1024,32,14) or fixed.shape!=(32,14) or cap!=229462016 or cost[fixed].sum()!=cap:
        raise ValueError("wrong historical panel or budget")
    high,low=map(int,np.unique(price)[::-1])
    base=[];best=[];slack=[];changed=0
    for v in err:
        a=np.asarray(v,dtype=np.float64).ravel();m=alloc(price,a,cap)
        # Independent optimum: enumerate expensive-group count, sort cheap gains once,
        # use direct top-count prefix totals rather than the candidate's mask.
        h=np.r_[0.,np.sort(a[price==high])[::-1].cumsum()]
        l=np.r_[0.,np.sort(a[price==low])[::-1].cumsum()]
        n=np.arange(min(len(h)-1,cap//high)+1)
        ref=(h[n]+l[np.minimum(len(l)-1,(cap-n*high)//low)]).max()
        paid=int(price[m].sum())
        if paid>cap or not np.isclose(a[m].sum(),ref,rtol=2e-13,atol=1e-10):
            raise ValueError("independent exact allocation disagrees")
        x=a[~fixed.ravel()].sum();y=a[~m].sum()
        if y>x+1e-9:raise ValueError("oracle worse than feasible fixed mask")
        base.append(x);best.append(y);slack.append(cap-paid)
        changed+=int(np.any(m.reshape(32,14).sum(1)!=fixed.sum(1)))
    base,best=map(np.array,(base,best))
    gains=[float(1-best[i:i+512].sum()/base[i:i+512].sum()) for i in (0,512)]
    return dict(positions=len(err),rate_cap=cap,prices=[low,high],halves=gains,
                gain=float(1-best.sum()/base.sum()),fixed_sse=float(base.sum()),oracle_sse=float(best.sum()),
                changed_quota_positions=changed,unused_bytes=[min(slack),max(slack)],
                ceiling_reaches_gate=min(gains)>=.05,deployable=False)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("reference inputs require assertions enabled")
    print(json.dumps(screen(Path(os.environ["FROZEN_QUOTA"])),sort_keys=True,allow_nan=False))
