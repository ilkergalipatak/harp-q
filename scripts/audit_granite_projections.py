"""Replay four deterministic expert-precision combinations and their design costs."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require,GPU
from audit_granite_dev import DEV
from harpq.granite_projection_probe import ARMS,budgets
from harpq.granite_progressive import quality_delta
from harpq.integrity import sha256_file

CONTROL="c15dcc3a8f7f4d3b305063c76ff3b5039c4f26d41803b25221da84db40c46561"


def audit(root,pins):
    ctrl=root.parent/"route-deterministic-v2"
    live=read(ctrl/"result.json",CONTROL)
    out={};loss={}
    for k,pin in zip(ARMS,pins,strict=True):
        z=read(root/k/"result.json",pin);f=root/k/"quality.npz"
        require((z["arm"],z["panel"],z["gpu"],z["control"])==(k,DEV,GPU,CONTROL)
                and sha256_file(f)==z["quality"],"wrong panel or weights control")
        with np.load(f,allow_pickle=False) as v:
            loss[k]=v["loss"];pred=v["pred"];routes=v["routes"]
        require(loss[k].shape==pred.shape==(64,64) and routes.shape==(64,64,24,8)
                and (np.diff(routes.astype("i2"),axis=-1)>0).all() and routes.max()<32
                and pred.min()>=0 and pred.max()<49152 and np.isfinite(loss[k]).all()
                and loss[k].min()>=0,"bad score panel")
        if k in ("bf16","w6"):
            cname="native" if k=="w6" else "bf16";p=ctrl/(cname+"-repeat.npz")
            require(sha256_file(p)==live["live_pins"][cname],"wrong live control")
            with np.load(p,allow_pickle=False) as ref:
                require(np.array_equal(loss[k],ref["plain0"]) and np.array_equal(pred,ref["plain1"])
                        and np.array_equal(routes,np.sort(ref["plain2"],axis=-1).transpose(0,2,1,3)),
                        "live predictions, losses or routes changed")
    for k,x in loss.items():
        file,h2d=budgets(k);extra=file-budgets("w6")[0];gain=float((loss["w6"]-x).mean())
        out[k]=dict(ppl=float(np.exp(x.mean())),vs_bf16=quality_delta(x,loss["bf16"],64),
                    vs_w6=quality_delta(x,loss["w6"],64),designed_file=file,designed_h2d=h2d,
                    nll_recovery=gain,extra_file_mib_per_recovered_nll=extra/2**20/gain if gain>0 else None)
    return dict(cells=out,panel=DEV,control=CONTROL,pins=pins,
                interaction_nll=float((loss["bf16"]-loss["input_bf16"]-loss["output_bf16"]+loss["w6"]).mean()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs=4)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),sort_keys=True,allow_nan=False))
