"""Separate fit/predict and score processes on already frozen Mistral development records."""
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

import numpy as np
from audit_middle_purchase import checked, prices
from middle_budget import alloc
from paid_quota import gain_estimate,with_quotas

OUT=Path(os.environ["OUT"])
POL="e85adf630aa76a772e423bc02dbba47b8fbad004b3d2ea2d4cf0a29dc6aee260"
ERR="464f339e92d17ca2550e1a320ac5f807660a8e2405f3ee74be2e17d2340f7167"
PLAN="74dd715a90b38d03c70cf2e288520ab240a900fb59e05438b8e39465ad67b54c"


def digest(p):
    with p.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def inputs():
    e=checked(Path("error.json"),ERR);p=checked(Path("policy.json"),POL)
    assert e["policy"]==POL and p["stage_reads"]==[448,224,0] and e["stage_reads"]==[448,448,224]
    for name,pin in (("scores",p["scores"]),("errors",e["errors"])):
        assert digest(Path(name+".npy"))==pin
    original=np.zeros(448,bool)
    original[checked(Path("budget.json"),PLAN)["dual"]["group_ids"]]=True
    assert original.sum()==217
    wire,extra,_,_=prices()
    assert np.all(extra==extra[:,0,None])
    return original.reshape(32,14),wire["full"],extra


def save(name,x):
    path=OUT/(name+".npy")
    with path.open("xb") as f:np.save(f,x,allow_pickle=False)
    return digest(path)


def fit():
    original,full,extra=inputs()
    # Hash the full artifact for identity, but only the fit slice of the
    # oracle's memory map participates in coefficients, counts or choices.
    fiterr=np.load("errors.npy",mmap_mode="r",allow_pickle=False)[:,:1024]
    energy=np.load("scores.npy",mmap_mode="r",allow_pickle=False)
    assert fiterr.shape==(32,1024,14) and energy.shape==(32,2048,14)
    prior=fiterr.mean(1);power=energy[:,:1024].mean(1)
    cap=int(extra[original].sum())
    best=alloc(extra.ravel(),prior.ravel(),cap).reshape(32,14)
    counts=best.sum(1)
    masks={"fixed":best,"primary":with_quotas(gain_estimate(prior,power,energy[:,1024:]),counts),
           "energy":with_quotas(energy[:,1024:],counts)}
    pins={k:save(k,x) for k,x in masks.items()}
    return dict(pins=pins,counts=counts.tolist(),budget=cap,fixed_price=int(extra[best].sum()),
                rows=1024,policy=POL,error=ERR,plan=PLAN)


def audit(pin):
    rec=checked(OUT/"fit.json",pin);original,full,extra=inputs()
    masks={}
    for name,h in rec["pins"].items():
        f=OUT/(name+".npy");assert digest(f)==h
        masks[name]=np.load(f,allow_pickle=False)
    counts=np.array(rec["counts"]);held=np.load("errors.npy",mmap_mode="r",allow_pickle=False)[:,1024:]
    assert held.shape==(32,1024,14) and np.isfinite(held).all() and (held>=0).all()
    masks["oracle"]=with_quotas(held,counts)
    masks["fixed"]=np.broadcast_to(masks["fixed"][:,None],held.shape)
    masks["original"]=np.broadcast_to(original[:,None],held.shape)
    loss={};result={};fixed=masks["fixed"]
    for k,m in masks.items():
        assert m.dtype==np.bool_ and m.shape==held.shape
        paid=(m*extra[:,None]).sum((0,2))
        if k!="original":
            assert (m.sum(2)==counts[:,None]).all() and (paid==rec["fixed_price"]).all()
        assert paid.max()<=rec["budget"]
        loss[k]=np.where(m,0.,held).sum(2)
        result[k]=dict(sse=float(loss[k].sum()),purchases=int(m.sum()//1024),
                       fixed_group_substitutions=int((m&~fixed).sum()),
                       changed_layer_positions=int(np.any(m!=fixed,axis=2).sum()),
                       projected_whole_bytes=int(full-5*(extra.sum()-paid[0])))
    for k in ("fixed","energy","primary"):assert (loss["oracle"]<=loss[k]+1e-8).all()
    def gain(n,d):return float(1-n.sum()/d.sum())
    for k,e in loss.items():
        result[k].update(gain=gain(e,loss["fixed"]),
            halves=[gain(e[:,i:i+512],loss["fixed"][:,i:i+512]) for i in (0,512)],
            parity=[gain(e[i::2],loss["fixed"][i::2]) for i in (0,1)])
    r=result["primary"]
    return dict(arms=result,passes=min(r["halves"])>=.05 and min(r["parity"])>=0,
                per_layer=counts.tolist(),native_cap=rec["budget"],native_paid=rec["fixed_price"],
                eval_positions=1024,new_confirmation_panel=False)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    if sys.argv[1]=="fit":data=fit()
    elif sys.argv[1]=="audit":data=audit(sys.argv[2])
    else:raise ValueError("unknown phase")
    print(json.dumps(data,sort_keys=True,allow_nan=False))
