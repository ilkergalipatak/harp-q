"""Feasible equal-byte static witnesses, fit without the held positions."""
import json
from pathlib import Path
import numpy as np
from audit_middle_purchase import array,checked,prices
from middle_budget import alloc
from middle_dual import fixed_dual
from middle_purchase import unpaid


def run():
    primary=checked(Path("summary.json"),"2c295c24ea91ec14d6d8ce12b29136d563049a6647c96532cdf461b983f3ba08")
    e=checked(Path("error.json"),"464f339e92d17ca2550e1a320ac5f807660a8e2405f3ee74be2e17d2340f7167")
    p=checked(Path("policy.json"),e["policy"])
    rows=array("errors.npy",e["errors"]);dyn=array("choices.npy",p["choices"])[:,1024:]
    val=rows[:,:1024].mean(1).ravel(); held=rows[:,1024:]
    w,extra,high,low=prices()
    budget,hi=w["request_range"]; assert budget==hi==primary["marginal_bills"]["dynamic"]
    cap,rem=divmod(budget-w["full"]+5*int(extra.sum()),5);assert rem==0
    split=alloc(extra.ravel(),val,int(cap)).reshape(32,14)
    paid=w["full"]-5*int(extra[~split].sum())
    assert paid<=budget
    saving=np.maximum(high-low,0).ravel()
    order=sorted(np.flatnonzero(saving>0),key=lambda i:(val[i]/saving[i],i))
    table=np.ones((32,14),bool)
    for i in order:
        table.flat[i]=False
        cost,storage=fixed_dual(w["flat"],high,low,table,5)
        if cost<=budget:break
    else:raise ValueError("no feasible dual control")
    dynamic=unpaid(held,dyn)
    assert float(dynamic.sum())==primary["pooled_sse"]["dynamic"]
    def summary(mask,bill):
        loss=unpaid(held,mask[:,None]); a=[slice(0,512),slice(512,None)]
        return dict(whole=bill,headroom=budget-bill,high_by_parity=[int(mask[j::2].sum()) for j in (0,1)],
                    group_ids=np.flatnonzero(mask.ravel()).tolist(),held_sse=float(loss.sum()),
                    dynamic_over_fixed=float(dynamic.sum()/loss.sum()),
                    halves_dynamic_over_fixed=[float(dynamic[:,s].sum()/loss[:,s].sum()) for s in a])
    return dict(budget=budget,split=summary(split,paid),dual=summary(table,cost),extra_dual_storage=storage,
                raw_stage_prices=sorted(set(map(int,extra.ravel()))))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require assertions")
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
