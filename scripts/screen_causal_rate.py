"""Separate fit/prediction and evaluation processes on frozen dense development records."""
import json
import os
from pathlib import Path
import sys
import numpy as np
from causal_rate import buy
from middle_budget import alloc
from paid_quota import gain_estimate
from screen_paid_quota import checked,digest,inputs

OUT=Path(os.environ["OUT"])
OLD=Path(os.environ["FROZEN_QUOTA"])
FIT="4c7478f52d2a16120d11583338e0d437c088b172be99f110adc3c563e1e35bf5"


def fixed():
    _,_,price=inputs()
    rec=checked(OLD/"fit.json",FIT)
    if digest(OLD/"fixed.npy")!=rec["pins"]["fixed"]:raise ValueError("changed fixed comparator")
    mask=np.load(OLD/"fixed.npy",allow_pickle=False)
    if price.shape!=mask.shape or price[mask].sum()!=rec["fixed_price"]:raise ValueError("fixed rate")
    return price,mask,rec["fixed_price"]


def predict():
    price,mask,cap=fixed()
    err=np.load("errors.npy",mmap_mode="r",allow_pickle=False)[:,:1024]
    energy=np.load("scores.npy",mmap_mode="r",allow_pickle=False)
    fit=err.mean(1);signals=gain_estimate(fit,energy[:,:1024].mean(1),energy[:,1024:])
    if not np.array_equal(alloc(price.ravel(),fit.ravel(),cap).reshape(mask.shape),mask):
        raise ValueError("different fit optimum")
    picks=np.array([buy(price,fit,signals[:,i],cap,alloc) for i in range(1024)])
    with (OUT/"causal.npy").open("xb") as f:np.save(f,picks,allow_pickle=False)
    return dict(pin=digest(OUT/"causal.npy"),positions=len(picks),fit=FIT,cap=cap)


def audit(pin):
    rec=checked(OUT/"predict.json",pin)
    if digest(OUT/"causal.npy")!=rec["pin"]:raise ValueError("unsealed mask")
    price,mask,cap=fixed()
    picks=np.load(OUT/"causal.npy",allow_pickle=False)
    err=np.load("errors.npy",mmap_mode="r",allow_pickle=False)[:,1024:].transpose(1,0,2).astype("f8")
    if picks.dtype!=bool or picks.shape!=err.shape or err.shape!=(1024,32,14):raise ValueError("invalid score input")
    rates=(picks*price).sum((1,2))
    if (rates>cap).any():raise ValueError("over budget")
    a=np.where(mask,0.,err).sum(2);b=np.where(picks,0.,err).sum(2)
    def gain(v,w):return float(1-v.sum()/w.sum())
    halves=[gain(b[i:i+512],a[i:i+512]) for i in (0,512)]
    parity=[gain(b[:,i::2],a[:,i::2]) for i in (0,1)]
    return dict(halves=halves,parity=parity,gain=gain(b,a),passes=min(halves)>=.05 and min(parity)>=0,
                fixed_sse=float(a.sum()),causal_sse=float(b.sum()),cap=cap,positions=1024,
                slack_range=[int(cap-rates.max()),int(cap-rates.min())],slack_mean=float((cap-rates).mean()),
                changed_quota_positions=int(np.any(picks.sum(2)!=mask.sum(1),axis=1).sum()))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("reference input checks require assertions enabled")
    if sys.argv[1]=="predict":result=predict()
    elif sys.argv[1]=="audit":result=audit(sys.argv[2])
    else:raise ValueError("unknown phase")
    print(json.dumps(result,sort_keys=True,allow_nan=False))
