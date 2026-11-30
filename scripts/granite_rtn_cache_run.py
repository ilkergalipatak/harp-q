"""Physical cache qualification/clock. A worker receives no oracle scores or publisher experts."""
import argparse,resource,time
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from audit_granite_control import GPU,read,require
from budget_scope import cgroup_mib,read_bytes
from granite_rtn_stream import MANIFEST,packet_model,device_weight
from granite_selected_cal import start
from granite_selected_clock import INPUTS
from harpq.granite_experts import expert_indices
from harpq.granite_progressive import name_for
from harpq.granite_rtn_cache import PrefixSlots
from harpq.integrity import sha256_file
from prepare_marian_bands import save

SLOTS="f5ac510d959adca33b33ada0df138ac50a0ee48699b4d6c6544963dff87730e6"
CELLS=("zero","frequency2","frequency4","seeded2","seeded4")
PERIODS=("zero","frequency2","frequency4","frequency4","frequency2","zero")


class Projection(torch.nn.Module):
    def __init__(self,old,slots):
        super().__init__()
        self.layer,self.part,self.idx,self.plan,self.host=old.layer,old.part,old.part_index,old.plan,old.host
        self.slots,self.trace=slots,[]

    def forward(self,x,sizes):
        ids=expert_indices(sizes)
        require(x.is_cuda and self.plan.group_ids.tolist()==ids,"not a single natural routed token")
        batches={};rows=[];out=[None]*8
        for j,(e,hi) in enumerate(zip(ids,self.plan.group_mask.tolist(),strict=True)):
            name=name_for(self.layer,e,self.part)
            raw,rec=self.slots.get(name,4 if hi else 3,self.host[j])
            batches.setdefault(rec[0],[]).append((j,raw));rows.append([e,*rec])
        shape=self.slots.reader.index[name]["shape"]
        require(tuple(x.shape)==(8,shape[1]),"wrong projection shape")
        for d,items in batches.items():
            weights=device_weight(torch.stack([raw for _,raw in items]),*shape,d)
            for w,(j,_) in zip(weights,items,strict=True):out[j]=F.linear(x[j:j+1],w)
        self.plan.record(torch.tensor([r[1]==4 for r in rows],device=x.device),self.idx)
        self.trace.append(rows)
        return torch.cat(out)


def model_for(a):
    ranks=read(a.ranks,SLOTS);g=0 if a.cell=="zero" else int(a.cell[-1])
    priority=ranks["frequency" if a.cell=="zero" else a.cell[:-1]]
    tiers={name_for(l,e,p):"gpu" if j<g else "ram" for l,row in enumerate(priority)
           for j,e in enumerate(row[:3*g]) for p in ("input","output")}
    model,plans=packet_model(a.core,a.manifest,a.pack,a.lib,"dynamic",np.zeros((24,32),int))
    old=model.model.layers[0].block_sparse_moe.input_linear
    copied=[0]
    def upload(buf):
        t=torch.from_numpy(buf).to(device="cuda")
        copied[0]+=t.numel()*t.element_size()
        return t
    store=PrefixSlots(old.reader,tiers,upload,torch.clone,torch.cat)
    projs=[]
    for layer in model.model.layers:
        block=layer.block_sparse_moe;pair=[]
        for k in ("input_linear","output_linear"):
            proj=Projection(getattr(block,k),store);setattr(block,k,proj);pair.append(proj)
        projs.append(pair)
    return model,plans,store,projs,copied


@torch.inference_mode()
def run(a,*,host_mib=6144):
    start(a.core,packed=True,host_mib=host_mib);cg=cgroup_mib(host_mib)
    require(a.period==-1 or a.cell==PERIODS[a.period],"unregistered period")
    model,plans,slots,projs,copied=model_for(a)
    shared=sum(p.numel()*p.element_size() for p in model.parameters())
    host_staging=projs[0][0].host.nbytes+slots.reader.raw.nbytes
    toks=torch.tensor(INPUTS,device="cuda")
    ref=[None,None];mem=[];clock=[]
    for rep in (range(-1,4) if a.period>=0 else (-1,)):
        ns=np.empty((2,7),dtype=np.int64)
        for req in ((0,1) if rep%2==0 else (1,0)):
            slots.clear();past=None;hashes=[];direct=[];transfers=[]
            torch.cuda.reset_peak_memory_stats()
            for j in range(7):
                v=toks[req:req+1,j:j+1];base=read_bytes();copy0=copied[0]
                torch.cuda.synchronize();begin=time.perf_counter_ns()
                z=model(input_ids=v,past_key_values=past,use_cache=True)
                torch.cuda.synchronize();ns[req,j]=time.perf_counter_ns()-begin
                direct.append(read_bytes()-base);transfers.append(copied[0]-copy0)
                past=z.past_key_values;logits=z.logits[0,0].float().cpu().numpy()
                require(logits.shape==(49152,) and np.isfinite(logits).all(),"bad logits")
                hashes.append(sha256(logits.tobytes()).hexdigest())
            kv=past.to_legacy_cache() if hasattr(past,"to_legacy_cache") else past
            require(len(kv)==24 and all(t.is_cuda and t.shape[-2]==7 for pair in kv for t in pair),"KV placement")
            owned=slots.storage_sizes();require(owned==slots.sizes(),"hidden expert allocation")
            w=dict(logits=hashes,h2d=transfers,payload=owned,
                   io=[[q.trace for q in pair] for pair in projs],
                   ordered=np.stack([np.concatenate(p.routes) for p in plans],1).tolist(),
                   applied=np.stack([[np.concatenate(a) for a in p.applied] for p in plans],-1).tolist())
            for pair in projs:
                for q in pair:q.trace=[]
            for p in plans:p.routes.clear();p.applied=[[],[]]
            if rep==-1:ref[req]=w
            else:require(w==ref[req],"a repeat changed bytes, depths, routes or logits")
            mem.append(dict(request=req,repeat=rep,kernel_read_bytes=direct,peak_cuda=torch.cuda.max_memory_allocated(),
                            peak_reserved=torch.cuda.max_memory_reserved(),kv=sum(t.numel()*t.element_size() for pair in kv for t in pair)))
            del past,kv,z
        if rep!=-1:clock.append(ns.tolist())
    save(a.out/"result.json",dict(cell=a.cell,period=a.period,gpu=GPU,slots=SLOTS,manifest=MANIFEST,inputs=INPUTS,
         witness=ref,ns=clock,memory=mem,shared=shared,host_staging=host_staging,torch=torch.__version__,
         rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,cgroup_peak=int((cg/"memory.peak").read_text())))
    print(sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cell",choices=CELLS)
    p.add_argument("period",type=int,choices=range(-1,6))
    for k in ("core","manifest","pack","lib","ranks","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
