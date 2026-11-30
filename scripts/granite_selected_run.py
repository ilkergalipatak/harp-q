"""Isolated dense language controls or genuine one-token selected expert packet reads."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from audit_granite_control import read,require
from granite_bf16_control import GPU
from granite_interval_dev import DEV,GROUP_DEV
from granite_packet_device import PackedExperts
from granite_progressive_run import create,greedy,score
from granite_selected_cal import start
from harpq.granite_progressive import dense_weight
from harpq.integrity import sha256_file
from prepare_marian_bands import save

FIT="bf78062edb767e0b9f810369a02e3ae39fb1d0ea33dbdc1a4341e5839f2a7f44"


class Plan:
    def __init__(self,policy,counts):
        self.policy=policy
        self.priority=torch.as_tensor(counts,device="cuda")*32-torch.arange(32,device="cuda")
        self.routes=[];self.applied=[[],[]]

    def route(self,module,args,out):
        ids=out[4].topk(8,dim=1).indices
        order=out[0]
        mask=torch.zeros_like(ids,dtype=torch.bool)
        if self.policy=="static":
            mask.scatter_(1,self.priority[ids].topk(2,dim=1).indices,True)
        elif self.policy=="reset":
            if self.empty_kv:mask[0,:2]=True
        else:
            k={"dynamic":2,"w6":0,"w8":8}[self.policy]
            mask[:,:k]=True
        self.order=order
        self.group_mask=mask.flatten()[order]
        self.group_ids=ids.flatten()[order]
        self.routes.append(ids.byte().cpu().numpy())

    def record(self,mask,part):
        raw=torch.empty_like(mask);raw[self.order]=mask
        bits=(raw.reshape(-1,8).long()*(1<<torch.arange(8,device=mask.device))).sum(1)
        self.applied[part].append(bits.byte().cpu().numpy())


class DenseExperts(nn.Module):
    def __init__(self,weights,plan,part,numerical=dense_weight):
        super().__init__()
        self.plan,self.part=plan,part
        high=torch.empty_like(weights)
        for e in range(32):
            original=weights[e].float().cpu().numpy()
            high[e].copy_(torch.from_numpy(numerical(original,4)))
            weights[e].copy_(torch.from_numpy(numerical(original,3)))
        self.register_buffer("low",weights.detach());self.register_buffer("high",high)

    def forward(self,x,sizes):
        mask=self.plan.group_mask
        self.plan.record(mask,self.part)
        outputs=[]
        for e,(inputs,use) in enumerate(zip(x.split(sizes),mask.split(sizes),strict=True)):
            if self.plan.policy=="w6":y=F.linear(inputs,self.low[e])
            elif self.plan.policy=="w8":y=F.linear(inputs,self.high[e])
            else:
                # Same dot-product shape as the native implementation at either depth.
                y=torch.where(use[:,None],F.linear(inputs,self.high[e]),F.linear(inputs,self.low[e]))
            outputs.append(y)
        return torch.cat(outputs)


class SelectedPacked(PackedExperts):
    def __init__(self,old,plan,part):
        super().__init__(old.reader,old.layer,old.part,old.depth,old.host)
        self.plan,self.part_index=plan,part

    def forward(self,x,sizes):
        ids=self.plan.group_ids.tolist(); high=self.plan.group_mask.tolist()
        require(len(ids)==8 and len(set(ids))==8,"one token required for direct reads")
        self.depths={e:4 if v else 3 for e,v in zip(ids,high,strict=True)}
        y=super().forward(x,sizes)
        # Record actual admitted depth, not the pre-I/O mask.
        records=self.trace[-1]
        require([r[0] for r in records]==ids,"packed projections used wrong expert slots")
        self.plan.record(torch.tensor([r[1]==4 for r in records],device=x.device),self.part_index)
        return y

    def requested_depth(self,expert):
        return self.depths[expert]


@torch.inference_mode()
def run(a):
    packed=a.backend=="stream";start(a.assets,packed)
    fit=read(a.fit,FIT)
    require((fit["gpu"],fit["panel"])==(GPU,GROUP_DEV),"wrong fit")
    plain=a.policy=="native8"
    require(not packed or (a.policy in ("dynamic","static") and a.mode=="greedy"),"bad physical arm")
    model=create(a,3 if packed else 4 if plain else 0)
    plans=[]
    if not plain:
        for i,layer in enumerate(model.model.layers):
            block=layer.block_sparse_moe
            p=Plan(a.policy,fit["counts"][i]);plans.append(p)
            block.router.register_forward_hook(p.route)
            for j,name in enumerate(("input_linear","output_linear")):
                old=getattr(block,name)
                setattr(block,name,SelectedPacked(old,p,j) if packed else DenseExperts(old.weight,p,j))
    if a.mode=="quality":
        result=dict(quality=score(model,a.panel,a.out,DEV,64))
    else:
        tok=AutoTokenizer.from_pretrained(a.assets,local_files_only=True,trust_remote_code=False)
        result=greedy(model,tok,a.backend,a.out)
    if plans:
        path=a.out/"witness.npz"
        with path.open("xb") as f:
            np.savez(f,ordered=np.stack([np.concatenate(p.routes) for p in plans],1),
                     applied=np.stack([[np.concatenate(v) for v in p.applied] for p in plans],-1))
        result["witness"]=sha256_file(path)
    result.update(policy=a.policy,backend=a.backend,mode=a.mode,fit=FIT,gpu=GPU,panel=DEV if a.mode=="quality" else None)
    save(a.out/"result.json",result);print(sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend",choices=("dense","stream"));p.add_argument("mode",choices=("quality","greedy"))
    p.add_argument("policy",choices=("static","dynamic","w6","w8","native8"))
    for k in ("assets","fit","out"):p.add_argument(k,type=Path)
    for k in ("lib","panel","pack"):p.add_argument("--"+k,type=Path)
    run(p.parse_args())
