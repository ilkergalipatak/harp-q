"""One fresh native 14-layer offload control inside a registered, no-swap scope."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import numpy as np
from thin_memory import host_scope, bounds
from harpq.conditional_up import CAL_INPUT
from harpq.integrity import sha256_file as H
from harpq.mixtral_wsl import gpu_lock,check_idle,verify_cuda_mask

GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"


def run(period,row,step_io=False,*,replication=False,admit_15=False):
    try:from harpq.native_resource_request import placement
    except ModuleNotFoundError as exc:
        if exc.name!="harpq.native_resource_request":raise
        from native_resource_request import placement
    layers=placement(period,row,step_io,replication,admit_15)
    root=Path(os.environ["ROOTR"])
    suite=root/"mistral-external-history-v1"
    lib=Path(os.environ["EXLIB"])
    gg=Path(os.environ["G"]);tool=suite/"control"
    pins=suite/"toolchain.sha256"
    assert H(pins)=="08d383e8edaf62ea6bdf18788f53301120a23b435e87443b74f632991df73fc3"
    sp.run(["sha256sum","--check","--status",str(pins)],check=True)
    if step_io:
        tool=suite/"control-io"
        assert H(tool)=="0413430d0812d46568a50588ee307f4fabcea2b5fffe9c2b03353ee2836b4532"
    ids=Path(os.environ["I"])
    assert H(ids)==CAL_INPUT and gg.stat().st_size==4368439488
    wire=" ".join(map(str,np.fromfile(ids,"<i8").reshape(64,64)[row])).encode()
    args=["bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",str(root),"--unshare-net"]
    for p in (tool,gg,lib,root/"lib"):args+=["--ro-bind",str(p),str(p)]
    args+=["--chdir","/",str(tool),str(gg),str(layers),"quality-history64"]
    cg=host_scope();idle=check_idle(GPU);verify_cuda_mask(GPU)
    env=dict(os.environ,OMP_NUM_THREADS="8",LD_LIBRARY_PATH=f"{lib}:{root}/lib:/usr/lib/wsl/lib")
    with open("board.csv","x") as board:
        mon=sp.Popen(["nvidia-smi","-i",GPU,"--query-gpu=uuid,memory.used",
                      "--format=csv,noheader,nounits","-lms","100"],stdout=board)
        try:
            with open("raw.f32","xb") as out,open("native.log","xb") as log:
                sp.run(args,input=wire,stdout=out,stderr=log,env=env,check=True,timeout=300)
        finally:
            mon.terminate()
            mon.wait(timeout=10)
    log=Path("native.log").read_text()
    assert re.findall(r"offloaded (\d+)/33 layers to GPU",log)==[str(layers)]
    ticks=[tuple(map(int,m)) for m in re.findall(r"^history_step (\d+) (\d+) (\d+)$",log,re.M)]
    assert [(p,n) for p,n,_ in ticks]==[(0,16)]+[(j,1) for j in range(16,64)] and all(ns>0 for _,_,ns in ticks)
    assert Path("raw.f32").stat().st_size==8192000 and np.isfinite(np.fromfile("raw.f32","<f4")).all()
    samples=[s.split(", ") for s in Path("board.csv").read_text().splitlines()]
    assert samples and all(u==GPU and m.isdecimal() for u,m in samples)
    events=(cg/"memory.events").read_text()
    assert dict(l.split() for l in events.splitlines())["oom_kill"]=="0"
    result=dict(period=period,row=row,scope=cg.name,gpu=GPU,idle=idle,layers=layers,ids=CAL_INPUT,
                wire=sha256(wire).hexdigest(),pins=H(pins),events=events,raw=H(Path("raw.f32")),
                log=H(Path("native.log")),board=H(Path("board.csv")),peak=max(int(m) for _,m in samples),
                host=int((cg/"memory.peak").read_text()),envelope=bounds(cg))
    if admit_15:result["purpose"]="resource-only"
    else:result["ms"]=[ns/1e6 for _,_,ns in ticks[1:9]]
    if step_io:result["instrument"]=H(tool)
    if replication:result["replication"]=True
    with open("receipt.json","x") as f:json.dump(result,f,sort_keys=True)
    print(period,row,result["peak"],flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("period",type=int);ap.add_argument("row",type=int)
    ap.add_argument("--step-io",action="store_true")
    ap.add_argument("--replication",action="store_true")
    ap.add_argument("--admit-15",action="store_true")
    args=ap.parse_args()
    with gpu_lock(GPU):run(args.period,args.row,args.step_io,replication=args.replication,admit_15=args.admit_15)
