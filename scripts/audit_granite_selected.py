"""Reconstruct equal-budget policy choices, quality comparisons and physical traffic."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from harpq.granite_progressive import quality_delta
from harpq.granite_selected import counts_from_routes,replay_choices,check_io
from harpq.integrity import sha256_file

FIT="bf78062edb767e0b9f810369a02e3ae39fb1d0ea33dbdc1a4341e5839f2a7f44"
REF="c15dcc3a8f7f4d3b305063c76ff3b5039c4f26d41803b25221da84db40c46561"
ORDER=("quality-w6","quality-native8","quality-w8","quality-static","quality-dynamic",
       "dense-static","stream-static","dense-dynamic","stream-dynamic")


def data(path,pin):
    require(sha256_file(path)==pin,"unsealed array: "+path.name)
    return np.load(path,allow_pickle=False)


def audit(root,pins):
    train=read(root.parent/"dev/panel.json",DEV)
    cal=read(root.parent/"group-dev/panel.json",GROUP_DEV)
    require(all(abs(i-j)>=129 for i in cal["starts"] for j in train["starts"]),"overlapping windows")
    def grams(rows):return {tuple(r[i:i+12]) for r in rows for i in range(len(r)-11)}
    require(not grams(train["rows"]).intersection(grams(cal["rows"])),"shared 12-grams")
    fit=read(root/"fit/fit.json",FIT)
    routes=data(root/"fit/routes.npy",fit["routes"])
    counts=counts_from_routes(routes)
    require(fit["panel"]==GROUP_DEV and fit["gpu"]==GPU and routes.shape==(4096,24,8)
            and np.array_equal(counts,fit["counts"]),"incorrect priority or calibration population")
    prior=root.parent/"route-deterministic-v2"
    live=read(prior/"result.json",REF)
    controls={}
    for k in ("bf16","native"):
        with data(prior/(k+"-repeat.npz"),live["live_pins"][k]) as f:
            controls[k]=[f[f"plain{i}"] for i in range(3)]
    losses={"bf16":controls["bf16"][0]};saved={};physical={};native8=None
    for name,pin in zip(ORDER,pins,strict=True):
        d=root/name;r=read(d/"result.json",pin)
        tag,policy=name.split("-");q=tag=="quality"
        require((r["policy"],r["mode"],r["backend"],r["fit"],r["gpu"],r["panel"])==
                (policy,"quality" if q else "greedy","dense" if tag!="stream" else tag,
                 FIT,GPU,DEV if q else None),"arm identity")
        if policy!="native8":
            with data(d/"witness.npz",r["witness"]) as w:
                ordered=w["ordered"];applied=w["applied"]
            require(ordered.shape==((4096 if q else 14),24,8),"incomplete plan")
            high=replay_choices(ordered,applied,policy,counts)
        if q:
            with data(d/"quality.npz",r["quality"]) as v:
                loss,pred,sets=[v[k] for k in ("loss","pred","routes")]
            require(loss.shape==pred.shape==(64,64) and np.isfinite(loss).all() and loss.min()>=0
                    and pred.min()>=0 and pred.max()<49152,"invalid predictions")
            if policy=="native8":
                native8=(loss,pred,sets);continue
            require(np.array_equal(np.sort(ordered,axis=-1),sets.reshape(4096,24,8)),"incorrect routing")
            if policy=="w6":
                a,b,c=controls["native"]
                require(np.array_equal(loss,a) and np.array_equal(pred,b)
                        and np.array_equal(ordered.reshape(64,64,24,8),c.transpose(0,2,1,3)),"W6 replay")
            if policy=="w8":
                require(all(np.array_equal(a,b) for a,b in zip(native8,(loss,pred,sets),strict=True)),"W8 replay")
            losses[policy]=loss
        else:
            logits=data(d/"greedy.npy",r["greedy"])
            require(logits.shape==(14,49152) and np.isfinite(logits).all() and
                    np.array_equal(np.sort(ordered,axis=-1).transpose(1,0,2),r["routes"]),"bad greedy oracle")
            if tag=="dense":
                require(not r["io"],"dense oracle reported disk I/O")
                saved[policy]=(r,ordered,applied,logits);continue
            old,oroutes,oapplied,ologits=saved[policy]
            require(all(r[k]==old[k] for k in ("inputs","generated")) and np.array_equal(ordered,oroutes)
                    and np.array_equal(applied,oapplied) and np.array_equal(logits,ologits),"physical mismatch")
            totals=np.zeros((14,2),dtype="i8")
            require(len(r["io"])==24,"wrong layer count")
            for i,pair in enumerate(r["io"]):
                require(len(pair)==2 and all(len(x)==14 for x in pair),"incomplete physical trace")
                for t in range(14):
                    totals[t]+=check_io(ordered[t,i],high[t,i],[p[t] for p in pair])
            require(np.all(totals==totals[0]),"variable traffic at fixed budget")
            physical[policy]=dict(file=int(totals[0,0]),h2d=int(totals[0,1]),verified_logits=logits.size,
                                  layer_steps=14*24,matrix_reads=14*24*8*2)
    require(physical["static"]==physical["dynamic"],"unmatched budgets")
    cells={k:dict(ppl=float(np.exp(x.mean())),vs_bf16=quality_delta(x,losses["bf16"],64)) for k,x in losses.items()}
    comparisons={k:quality_delta(losses["dynamic"],losses[k],64) for k in ("static","w6","w8")}
    passed=(cells["dynamic"]["vs_bf16"]["pass_1pct"] and
            all(comparisons[k]["upper95_ratio"]<1 for k in ("static","w6")))
    return dict(cells=cells,dynamic_vs=comparisons,physical=physical,promote=bool(passed),fit=FIT,pins=pins)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs=9)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),allow_nan=False,sort_keys=True))
