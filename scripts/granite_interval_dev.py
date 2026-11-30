"""Development-only screen. Workers have no access to the sealed WikiText test panel."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import torch
from budget_scope import cgroup
from granite_progressive_run import create, score
from granite_bf16_control import GPU
from harpq.granite_progressive import dense_weight
from harpq.granite_intervals import interval, rtn

DEV="c1134881bcd0126ae7536b73e1fabe0c9259553a6fa00468040901b011b0670c"
ARMS=("bf16","legacy4","legacy6","legacy8","interval6","interval8","rtn6","rtn8")
GROUP_DEV="187723548b7ec5f3c4d7baf12fadf22df8b8e3e41208db3c1ae85d117de0b437"
GROUP_ARMS=("bf16","i128w6","i128w8","i32w6","i32w8","r32w6")


@torch.inference_mode()
def run(a):
    cgroup(6);torch.set_num_threads(2)
    if getattr(a,"deterministic",False):
        torch.use_deterministic_algorithms(True)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU or torch.cuda.device_count()!=1:raise ValueError("GPU 0")
    a.backend="dense";d=0 if a.arm=="bf16" else int(a.arm[-1])//2
    pin=DEV
    if a.group_panel:
        if a.arm not in GROUP_ARMS:raise ValueError("wrong group study arm")
        group=128 if a.arm in ("bf16","i128w6","i128w8") else 32
        fn=(lambda w,d:rtn(w,2*d,group)) if a.arm.startswith("r") else (lambda w,d:interval(w,d,group))
        pin=GROUP_DEV
    else:
        if a.arm not in ARMS:raise ValueError("wrong original development arm")
        fn=interval if a.arm.startswith("interval") else (lambda w,d:rtn(w,2*d)) if a.arm.startswith("rtn") else dense_weight
    model=create(a,d,fn)
    h=score(model,a.panel,a.out,pin,64)
    with (a.out/"result.json").open("x") as f:
        z=dict(arm=a.arm,quality=h,panel=pin,gpu=GPU)
        if getattr(a,"deterministic",False):z["deterministic"]=torch.are_deterministic_algorithms_enabled()
        json.dump(z,f,sort_keys=True)
    print(a.arm,h,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("arm",choices=ARMS+GROUP_ARMS)
    p.add_argument("--group-panel",action="store_true")
    p.add_argument("--deterministic",action="store_true")
    for k in ("assets","panel","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
