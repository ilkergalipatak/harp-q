from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from harpq.granite_progressive import quality_delta
from harpq.integrity import sha256_file
from harpq.mistral_mixed import TRAIN_SHA

DEV="c1134881bcd0126ae7536b73e1fabe0c9259553a6fa00468040901b011b0670c"
ARMS=("bf16","legacy4","legacy6","legacy8","interval6","interval8","rtn6","rtn8")
GROUP_DEV="187723548b7ec5f3c4d7baf12fadf22df8b8e3e41208db3c1ae85d117de0b437"
GROUP_ARMS=("bf16","i128w6","i128w8","i32w6","i32w8","r32w6")


def audit(root,pins,group_panel=False):
    sha,seed,arms=(GROUP_DEV,620416,GROUP_ARMS) if group_panel else (DEV,620415,ARMS)
    panel=read(root/"panel.json",sha)
    require(panel["sha"]==TRAIN_SHA and panel["seed"]==seed and len(panel["starts"])==64,"dev split")
    if group_panel:
        old=read(root.parent/"dev/panel.json",DEV)
        require(all(abs(s-t)>=129 for s in old["starts"] for t in panel["starts"]),"overlapping train panels")
        def grams(rows):return {tuple(r[i:i+12]) for r in rows for i in range(len(r)-11)}
        require(grams(old["rows"]).isdisjoint(grams(panel["rows"])),"shared 12-grams")
    targets=np.asarray(panel["rows"])[:,1:];require(targets.shape==(64,64),"targets")
    losses={};cells={};selected=None
    for arm,pin in zip(arms,pins,strict=True):
        z=read(root/arm/"result.json",pin)
        require((z["arm"],z["gpu"],z["panel"])==(arm,GPU,sha),"dev identity")
        path=root/arm/"quality.npz";require(sha256_file(path)==z["quality"],"scores sha")
        with np.load(path,allow_pickle=False) as v:
            x,p=v["loss"],v["pred"]
            require(x.shape==p.shape==targets.shape and x.dtype==np.float64 and np.isfinite(x).all() and
                    x.min()>=0 and np.all((p>=0)&(p<49152)),"invalid scores")
        losses[arm]=x
        cells[arm]=dict(ppl=float(np.exp(x.mean())),vs_bf16=quality_delta(x,losses["bf16"],64),
                        target_top1=int((p==targets).sum()))
    for depth in (6,8):
        name=f"i32w{depth}" if group_panel else f"interval{depth}"
        control=f"i128w{depth}" if group_panel else f"legacy{depth}"
        test="vs_group128" if group_panel else "vs_legacy"
        c=cells[name];c[test]=quality_delta(losses[name],losses[control],64)
        if not group_panel:c["vs_rtn"]=quality_delta(losses[name],losses[f"rtn{depth}"],64)
        if selected is None and c["vs_bf16"]["pass_1pct"] and c[test]["upper95_ratio"]<1:
            selected=name
    return dict(panel=sha,pins=pins,cells=cells,targets=4096,selected=selected,development_only=True)


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("root",type=Path);p.add_argument("pins",nargs="+")
    p.add_argument("--group-panel",action="store_true");a=p.parse_args()
    print(json.dumps(audit(a.root,a.pins,a.group_panel),sort_keys=True,allow_nan=False))
