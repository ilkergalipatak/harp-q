"""Reconstruct two-suffix errors from unrounded BF16 words, then cross-fit on the other panel."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_selected import data
from audit_granite_pair import ledger
from harpq.granite_headroom import bf16_values,counterfactuals,fit,score_panel
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

def source(study,pin):
    file=study/"capture.sha256";require(sha256_file(file)==pin,"capture pin")
    cap=ledger(file);require(set(cap)=={"admission.json","A/receipt.json","B/receipt.json"},"incomplete capture")
    verify_admission(GPU,read(study/"admission.json",cap["admission.json"]))
    return cap

def reduce_panel(study,label,cap):
    v=read(study/label/"receipt.json",cap[f"{label}/receipt.json"])
    i="AB".index(label);pin=(DEV,GROUP_DEV)[i];folder=("dev","group-dev")[i]
    root=study.parent;d=root/"rtn-mixed-v1"/("dynamic-"+label)
    prior=dict((p,h) for h,p in (x.split() for x in
               (Path(__file__).resolve().parents[1]/"docs/evidence/granite-rtn-mixed.sha256").read_text().splitlines()))
    record=read(d/"result.json",prior[f"rtn-mixed-v1/dynamic-{label}/result.json"])
    rows=read(root/folder/"panel.json",pin)["rows"][:8]
    require(v["panel"]==pin==record["panel"] and v["dynamic"]==prior[f"rtn-mixed-v1/dynamic-{label}/result.json"]
            and v["pack"]=="6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f","wrong source")
    require(set(v["files"])=={name for j in range(8) for name in (f"input-{j}.npz",f"expert-{j}.npy")},"wrong windows")
    with data(d/"witness.npz",record["witness"]) as f:ref=f["ordered"][:512].reshape(8,64,24,8)
    with data(d/"quality.npz",record["quality"]) as f:nll=f["loss"][:8]
    bins={k:[] for k in ("ids","gates","gain","errors")}
    for j in range(8):
        def filename(s):return study/label/s
        name=f"input-{j}.npz"
        with data(filename(name),v["files"][name]) as f:
            ids=f["ids"];gates=bf16_values(f["gate"]);x=bf16_values(f["x"])
            require(np.array_equal(f["tokens"],rows[j]) and np.array_equal(f["loss"],nll[j])
                    and np.array_equal(ids.transpose(1,0,2),ref[j]) and x.shape==(24,64,1024),"invalid live input")
        name=f"expert-{j}.npy";require(sha256_file(filename(name))==v["files"][name],"changed counterfactual")
        values=np.load(filename(name),allow_pickle=False,mmap_mode="r")
        require(values.shape==(24,3,64,8,1024) and gates.shape==ids.shape,"invalid expert capture")
        outcomes=[counterfactuals(g,*bf16_values(y)) for g,y in zip(gates,values,strict=True)]
        err,benefit=(np.stack(lst,axis=1) for lst in zip(*outcomes,strict=True))
        for k,val in zip(bins,(ids.transpose(1,0,2),gates.transpose(1,0,2),benefit,err),strict=True):bins[k].append(val)
    with (study/f"compact-{label}.npz").open("xb") as f:np.savez(f,**{k:np.stack(lst) for k,lst in bins.items()})

def report(study,cap_pin,compact_pin):
    cap=source(study,cap_pin);ledger_file=study/"compact.sha256";require(sha256_file(ledger_file)==compact_pin,"changed compact")
    pins=ledger(ledger_file);require(set(pins)=={f"compact-{p}.npz" for p in "AB"},"wrong cross-fit cohort")
    panels={};tables={}
    for p in "AB":
        n=f"compact-{p}.npz"
        with data(study/n,pins[n]) as f:ids,g,delta,err=(f[k] for k in ("ids","gates","gain","errors"))
        require(ids.shape==g.shape==delta.shape==(8,64,24,8) and err.shape==(8,64,24,28),"wrong shape")
        rec=read(study/p/"receipt.json",cap[f"{p}/receipt.json"])
        require(rec["panel"]==(DEV if p=="A" else GROUP_DEV),"panels interchanged")
        old=study.parent/"rtn-mixed-v1"/("dynamic-"+p)
        archive=read(old/"result.json",rec["dynamic"])
        with data(old/"witness.npz",archive["witness"]) as f:
            require(np.array_equal(f["ordered"][:512].reshape(8,64,24,8),ids),"different compact routes")
        tables[p]=fit(ids.reshape(512,24,8),delta.reshape(512,24,8));panels[p]=(ids,g,err)
    res={p:score_panel(*panels[p],tables[other]) for p,other in (("A","B"),("B","A"))}
    return dict(panels=res,capture=cap_pin,compact=compact_pin,positions_per_panel=512,layer_positions_per_panel=12288,
                passes=all(r["passes"] for r in res.values()),measures_ppl=False,measures_speed=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("capture")
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--reduce",choices="AB");m.add_argument("--compact")
    a=p.parse_args()
    if a.reduce:reduce_panel(a.study,a.reduce,source(a.study,a.capture))
    else:print(json.dumps(report(a.study,a.capture,a.compact),sort_keys=True,allow_nan=False))
