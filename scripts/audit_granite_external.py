"""Replay independent offload scores against native BF16; suitable for Mac or WSL."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_rtn8 import GROUP_REPORT
from audit_granite_selected import REF,data
from granite_external_run import GGUF,LAYOUT,RECORD,INPUTS,LIBS
from harpq.granite_gguf import compare_scores
from harpq.granite_progressive import quality_delta
from harpq.integrity import sha256_file


def audit(root,pins,exe):
    pr=root.parent.parent;gr=pr.parent
    meta=read(root/"layout/proof.json",LAYOUT)
    require(meta["weights"]==1334625280 and meta["gguf"]==GGUF,"reconstruction proof")
    d=gr/"original";orig=read(d/"result.json","b839755d5a4f3eb2cb74df042fb5cfee26c04a8ae449a961df0cc7af396d0aed")
    native=data(d/"logits.npy",orig["logits"])
    require(np.array_equal(np.reshape(orig["ids"],(2,7)),INPUTS),"unmatched history")
    d=pr/"route-deterministic-v2";a=read(d/"result.json",REF)
    with data(d/"bf16-repeat.npz",a["live_pins"]["bf16"]) as z:base_a=z["plain0"],z["plain1"]
    d=pr/"group-deterministic-v1";record=read(d/"audit.json",GROUP_REPORT)
    d=d/"a/bf16";b=read(d/"result.json",record["pins"][0])
    with data(d/"quality.npz",b["quality"]) as z:base_b=z["loss"],z["pred"]
    cells={}
    for layers,pin in zip((25,4),pins,strict=True):
        d=root/f"l{layers}";r=read(d/"result.json",pin)
        require([r[k] for k in ("gguf","layout","exe","libs","layers","gpu","inputs","panels")]==
                [GGUF,LAYOUT,exe,LIBS,layers,GPU,INPUTS,[DEV,GROUP_DEV]],"incorrect cell")
        def raw(key,dtype,shape):
            path=d/(key+".bin");require(sha256_file(path)==r[key],"unsealed scores")
            return np.fromfile(path,dtype=dtype).reshape(shape)
        fixed=compare_scores(native,raw("fixed","<f4",(14,49152)));panels={}
        for k,(loss,pred),folder,h in (("A",base_a,"dev",DEV),("B",base_b,"group-dev",GROUP_DEV)):
            v=raw(k,RECORD,(64,64));ids=np.array(read(pr/folder/"panel.json",h)["rows"])
            require(loss.shape==pred.shape==(64,64) and np.array_equal(v["target"],ids[:,1:])
                    and np.isfinite(v["loss"]).all() and v["loss"].min()>=0
                    and 0<=v["pred"].min()<=v["pred"].max()<49152,"bad independent scoring")
            ratio=float(np.exp((v["loss"]-loss).mean()))
            panels[k]=dict(ppl=float(np.exp(v["loss"].mean())),native=float(np.exp(loss.mean())),ratio=ratio,
                top1_matches=int((v["pred"]==pred).sum()),paired=quality_delta(v["loss"],loss,64),pass_all=1/1.01<=ratio<=1.01)
        cells[str(layers)]=dict(fixed=fixed,panels=panels,pass_all=fixed["pass_all"] and all(p["pass_all"] for p in panels.values()))
    return dict(cells=cells,pass_all=all(c["pass_all"] for c in cells.values()),pins=pins,exe=exe,gguf=GGUF)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("exe");p.add_argument("pins",nargs=2)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins,a.exe),sort_keys=True,allow_nan=False))
