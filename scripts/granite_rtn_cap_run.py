"""Matched input histories, measured allocator admission, unrestricted original native control."""
import argparse,time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from audit_granite_control import GPU,require
from granite_progressive_run import create
from granite_rtn_cache_run import run as run_slots
from granite_selected_cal import start
from granite_selected_clock import INPUTS
from prepare_marian_bands import save

CAP=640<<20


def enforce(cap=CAP):
    require(cap in (320<<20,CAP),"unregistered engine cap")
    gpu=0;total=torch.cuda.get_device_properties(gpu).total_memory
    free,_=torch.cuda.mem_get_info(gpu);require(free>3*(1<<30),"insufficient headroom for isolated cap probe")
    torch.cuda.set_per_process_memory_fraction(cap/total,gpu)
    limit=round(torch.cuda.get_per_process_memory_fraction(gpu)*total)
    require(limit==cap,"allocator did not retain cap")
    p=torch.empty(1<<20,dtype=torch.uint8,device="cuda");del p
    try:torch.empty(cap+(1<<20),dtype=torch.uint8,device="cuda")
    except torch.OutOfMemoryError:pass
    else:raise ValueError("allocator cap was not enforced")
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    return dict(limit=limit,device_total=total,free_before=free,probe_bytes=[1<<20,cap+(1<<20)])


@torch.inference_mode()
def native(a):
    model=create(SimpleNamespace(backend="dense",assets=a.core),0)
    toks=torch.tensor(INPUTS,device="cuda");ref=[None,None];rows=[]
    torch.cuda.reset_peak_memory_stats()
    for rep in range(-1,4):
        ns=np.empty((2,7),dtype="i8")
        for q in ((0,1) if rep%2==0 else (1,0)):
            past=None;hashes=[]
            for j in range(7):
                x=toks[q:q+1,j:j+1];torch.cuda.synchronize();begin=time.perf_counter_ns()
                z=model(input_ids=x,past_key_values=past,use_cache=True)
                torch.cuda.synchronize();ns[q,j]=time.perf_counter_ns()-begin
                past=z.past_key_values;logits=z.logits[0,0].float().cpu().numpy()
                require(past is not None and logits.shape==(49152,) and np.isfinite(logits).all(),"bad original")
                hashes.append(sha256(logits.tobytes()).hexdigest())
            if rep==-1:ref[q]=hashes
            else:require(hashes==ref[q],"unstable BF16 reference")
            del past,z
        if rep>=0:rows.append(ns.tolist())
    return dict(inputs=INPUTS,witness=ref,ns=rows,param_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                cuda=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


def run(a):
    packed=a.cell.startswith("frequency");start(a.core,packed)
    receipt=dict(cell=a.cell,gpu=GPU,probe=enforce() if a.cell!="native" else None)
    if packed:
        a.period=-1;run_slots(a);receipt["admitted"]=True
    elif a.cell=="native-cap":
        try:model=create(SimpleNamespace(backend="dense",assets=a.core),0)
        except torch.OutOfMemoryError as e:
            receipt.update(admitted=False,exception=type(e).__name__,at="original model placement")
        else:receipt.update(admitted=True,param_bytes=sum(p.numel()*p.element_size() for p in model.parameters()))
    else:receipt.update(admitted=True,**native(a))
    save(a.out/"admission.json",receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cell",choices=("frequency2","frequency4","native-cap","native"))
    for k in ("core","out"):p.add_argument(k,type=Path)
    for k in ("manifest","pack","lib","ranks"):p.add_argument("--"+k,type=Path)
    run(p.parse_args())
