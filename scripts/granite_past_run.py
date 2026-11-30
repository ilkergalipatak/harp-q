"""Controlled full-model numerical oracle: identical scored block with zero/eight real past IDs."""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from audit_granite_control import read,require,GPU
from audit_granite_dev import DEV,GROUP_DEV
from budget_scope import save
from granite_progressive_run import create
from granite_selected_cal import start
from granite_selected_run import DenseExperts,Plan
from harpq.granite_past import FIT_FOR,PAST_PINS
from harpq.granite_rtn_mixed import midpoint
from harpq.integrity import sha256_file


def build_model(a):
    a.backend="dense"
    model=create(a,0);plans=[]
    if a.arm!="bf16":
        counts=np.zeros((24,32),dtype=np.int64)
        if a.arm in ("static","dynamic"):
            fit=read(a.fit,FIT_FOR[a.label])
            require(fit["panel"]!={"A":DEV,"B":GROUP_DEV}[a.label] and fit["arm"]=="w6" and fit["gpu"]==GPU,"bad cross-fit")
            counts=fit["counts"]
        for i,layer in enumerate(model.model.layers):
            b=layer.block_sparse_moe;p=Plan(a.arm,counts[i]);plans.append(p)
            b.router.register_forward_hook(p.route)
            for j,k in enumerate(("input_linear","output_linear")):
                setattr(b,k,DenseExperts(getattr(b,k).weight,p,j,midpoint))
    if a.arm=="reset":
        def begin(module,args,kwargs):
            require(kwargs["input_ids"].shape[0]==1 and kwargs["use_cache"],"expected single KV session")
            kv=kwargs.get("past_key_values")
            length=0 if kv is None else kv.get_seq_length() if hasattr(kv,"get_seq_length") else kv[0][0].shape[-2]
            for p in plans:p.empty_kv=length==0
        model.register_forward_pre_hook(begin,with_kwargs=True)
    return model,plans


@torch.inference_mode()
def run(a):
    start(a.assets);pin=PAST_PINS[a.label]
    inputs=read(a.panel,pin);rows=np.asarray(inputs["rows"],dtype=np.int64)
    require(rows.shape==(64,73) and inputs["panel"]=={"A":DEV,"B":GROUP_DEV}[a.label] and inputs["prefix"]==8,"input identity")
    model,plans=build_model(a)
    receipt=dict(gpu=GPU,arm=a.arm,panel=pin,fit=FIT_FOR[a.label] if a.arm in ("dynamic","static") else None)
    for width in (0,8):
        loss=[];pred=[]
        for row in rows:
            t=torch.from_numpy(row).cuda();kv=None
            if width:
                kv=model(input_ids=t[:8][None],use_cache=True).past_key_values
                require(len(kv)==24 and all(k.is_cuda and v.is_cuda and k.shape[-2]==v.shape[-2]==8 for k,v in kv),"invalid past")
            z=model(input_ids=t[8:-1][None],past_key_values=kv,use_cache=True,output_router_logits=True)
            logits=z.logits[0].double()
            require(logits.shape==(64,49152),"incomplete scored block")
            loss.append(F.cross_entropy(logits,t[9:],reduction="none").cpu().numpy())
            pred.append(logits.argmax(1).int().cpu().numpy())
        fields=dict(loss=np.stack(loss),pred=np.stack(pred),targets=rows[:,9:])
        if plans:
            fields["ordered"]=np.stack([np.concatenate(p.routes) for p in plans],1)
            fields["applied"]=np.stack([[np.concatenate(v) for v in p.applied] for p in plans],-1)
            for p in plans:p.routes.clear();p.applied=[[],[]]
        path=a.out/f"prefix{width}.npz"
        with path.open("xb") as f:np.savez_compressed(f,**fields)
        receipt[str(width)]=sha256_file(path)
    save(a.out/"result.json",receipt);print(a.label,a.arm,sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("arm",choices=("bf16","static","dynamic","reset","w6"))
    p.add_argument("label",choices=("A","B"))
    for name in ("assets","panel","fit","out"):p.add_argument(name,type=Path)
    run(p.parse_args())
