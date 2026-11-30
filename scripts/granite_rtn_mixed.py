"""Full-model development arms or independent greedy oracles for group32 packets."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from audit_granite_control import read,require,GPU
from granite_interval_dev import DEV,GROUP_DEV
from granite_progressive_run import create,score,greedy
from granite_selected_cal import start
from granite_selected_run import Plan,DenseExperts
from harpq.granite_rtn_mixed import midpoint
from harpq.granite_intervals import rtn
from harpq.granite_selected import counts_from_routes
from harpq.integrity import sha256_file
from prepare_marian_bands import save


@torch.inference_mode()
def run(a):
    start(a.assets);a.backend="dense"
    panels={"A":DEV,"B":GROUP_DEV};pin=panels[a.panel_id];opposite=panels["B" if a.panel_id=="A" else "A"]
    mixed=a.arm in ("static","dynamic")
    depth=0 if mixed else {"w4":2,"w6":3,"w8":4,"rtn4":2,"rtn6":3}[a.arm]
    def numeric(w,d):
        if a.arm=="rtn4":
            g=w.reshape(-1,32);s=(abs(g).max(1,keepdims=True)/7).astype("f2").astype("f4")
            return (np.rint(g/np.where(s>0,s,1)).clip(-7,7)*s).reshape(w.shape)
        return rtn(w,6,32) if a.arm=="rtn6" else midpoint(w,d)
    model=create(a,depth,numeric);plans=[];observe=[[] for _ in range(24)]
    if mixed:
        fit=read(a.fit,a.fit_pin);require(fit["panel"]==opposite and fit["arm"]=="w6","calibration leakage")
    for i,layer in enumerate(model.model.layers):
        block=layer.block_sparse_moe
        if mixed:
            plan=Plan(a.arm,fit["counts"][i]);plans.append(plan)
            block.router.register_forward_hook(plan.route)
            for j,k in enumerate(("input_linear","output_linear")):
                setattr(block,k,DenseExperts(getattr(block,k).weight,plan,j,midpoint))
        elif a.arm=="w6":
            def hook(m,args,out,i=i):observe[i].append(out[4].topk(8,dim=1).indices.byte().cpu().numpy())
            block.router.register_forward_hook(hook)
    res=dict(arm=a.arm,gpu=GPU,panel=pin,fit=a.fit_pin,mode=a.mode)
    if a.mode=="quality":res["quality"]=score(model,a.panel,a.out,pin,64)
    else:
        tok=AutoTokenizer.from_pretrained(a.assets,local_files_only=True,trust_remote_code=False)
        res.update(greedy(model,tok,"dense",a.out))
    if mixed or a.arm=="w6":
        x=np.stack([np.concatenate(v) for v in ([p.routes for p in plans] if mixed else observe)],1)
        vals=dict(ordered=x)
        if mixed:vals["applied"]=np.stack([[np.concatenate(v) for v in p.applied] for p in plans],-1)
        else:res["counts"]=counts_from_routes(x).tolist()
        path=a.out/"witness.npz"
        with path.open("xb") as f:np.savez(f,**vals)
        res["witness"]=sha256_file(path)
    save(a.out/"result.json",res)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("arm",choices=("w4","w6","w8","static","dynamic","rtn4","rtn6"))
    p.add_argument("panel_id",choices=("A","B"));p.add_argument("mode",choices=("quality","greedy"))
    for k in ("assets","out"):p.add_argument(k,type=Path)
    p.add_argument("--panel",type=Path);p.add_argument("--fit",type=Path);p.add_argument("--fit-pin")
    run(p.parse_args())
