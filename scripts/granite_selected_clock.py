"""ABBA wall clock, two fixed histories; single foreground GPU worker at a time."""
import argparse
from hashlib import sha256
from pathlib import Path
import time
import numpy as np
import torch
from audit_granite_control import require
from granite_bf16_control import GPU
from granite_selected_cal import start
from granite_selected_run import Plan,SelectedPacked
from granite_progressive_run import create
from prepare_marian_bands import save

INPUTS=((1318,4253,28089,821,225,35,34),(16016,3741,20573,1412,322,13587,438))
ABBA=("dynamic","w8","w8","dynamic")


@torch.inference_mode()
def run(a):
    packed=a.period>=0
    start(a.assets,packed)
    a.backend="stream" if packed else "dense"
    policy=ABBA[a.period] if packed else "w8"
    new=a.codec=="HQRG3201"
    if new:
        from granite_rtn_stream import packet_model,MANIFEST
        from harpq.granite_rtn_mixed import midpoint
        if packed:model,states=packet_model(a.assets,a.manifest,a.pack,a.lib,policy,np.zeros((24,32),dtype="i8"))
        else:model=create(a,4,midpoint)
    else:model=create(a,3 if packed else 4)
    if not new:states=[]
    if packed and not new:
        for l in model.model.layers:
            block=l.block_sparse_moe;p=Plan(policy,[0]*32);states.append(p)
            block.router.register_forward_hook(p.route)
            for j,k in enumerate(("input_linear","output_linear")):
                setattr(block,k,SelectedPacked(getattr(block,k),p,j))
    tokens=torch.tensor(INPUTS,device="cuda")
    signatures=[None,None];logs=[]
    for repeat in range(-1,4) if packed else (-1,):
        clocks=np.empty((2,7),dtype="i8")
        for req in ((0,1) if repeat%2==0 else (1,0)):
            past=None;hashes=[]
            for j in range(7):
                t=tokens[req:req+1,j:j+1]
                torch.cuda.synchronize();begin=time.perf_counter_ns()
                z=model(input_ids=t,past_key_values=past,use_cache=True)
                torch.cuda.synchronize();clocks[req,j]=time.perf_counter_ns()-begin
                past=z.past_key_values;require(past is not None,"missing active KV")
                x=z.logits[0,0].float().cpu().numpy()
                require(x.shape==(49152,) and np.isfinite(x).all(),"bad decoder scores")
                hashes.append(sha256(x.tobytes()).hexdigest())
            witness=dict(logits=hashes)
            if packed:
                io=[]
                for l in model.model.layers:
                    pair=[]
                    for k in ("input_linear","output_linear"):
                        proj=getattr(l.block_sparse_moe,k)
                        pair.append(proj.trace[:]);proj.trace.clear()
                    io.append(pair)
                witness.update(ordered=np.stack([np.concatenate(p.routes) for p in states],1).tolist(),
                               applied=np.stack([[np.concatenate(v) for v in p.applied] for p in states],-1).tolist(),
                               io=io)
                for p in states:
                    p.routes.clear();p.applied=[[],[]]
            if repeat==-1:signatures[req]=witness
            else:require(witness==signatures[req],"repeat changed logits, routes, depths or actual file bytes")
        if repeat!=-1:logs.append(clocks.tolist())
    save(a.out/"result.json",dict(policy=policy,period=a.period,gpu=GPU,inputs=INPUTS,
                                  warmup=1 if packed else 0,ns=logs,witness=signatures,torch=torch.__version__,
                                  **(dict(codec=a.codec,manifest=MANIFEST) if new else {})))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("period",type=int,choices=range(-1,4))
    for k in ("assets","out"):p.add_argument(k,type=Path)
    for k in ("pack","lib"):p.add_argument("--"+k,type=Path)
    p.add_argument("--codec",choices=("HQRA0001","HQRG3201"),default="HQRA0001")
    p.add_argument("--manifest",type=Path)
    run(p.parse_args())
