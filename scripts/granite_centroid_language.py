"""Numerical development oracle; compare actual authenticated original and alternate W6 decodes."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from audit_granite_control import read,require
from audit_granite_dev import DEV,GROUP_DEV
from fit_granite_centroids import report
from granite_progressive_run import create,score
from granite_refinement_capture import Bank,DYNAMIC
from granite_rtn_stream import device_weight,open_reader,MANIFEST
from granite_selected_cal import start
from granite_selected_run import Plan
from harpq.granite_centroids import weight
from harpq.granite_progressive import name_for
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file
from prepare_marian_bands import save

FIT="9c74f5df1c90934782657d79e2367c054f87a17e0c38c1d1cc347e5ae9864648"

@torch.inference_mode()
def build_banks(a):
    fit=read(a.fit/"fit.json",FIT)
    require(fit["passes"] and fit["interpretation"]=="HQRG3201-W6Centroid-v1"
            and fit==report(a.fit,fit["moments"]),"unqualified W6 table")
    tables=np.frombuffer(bytes.fromhex(fit["table_hex_le"]),"<f2").reshape(2,32).copy()
    start(a.assets);model=create(SimpleNamespace(backend="dense",assets=a.assets),0)
    wire=a.root/"rtn-wire-v1";_,reader=open_reader(wire/"manifest.json",wire/"pack",a.lib)
    buf=np.empty(reader.max_payload,"u1");banks=[];plans=[];elements=0
    for i,layer in enumerate(model.model.layers):
        block=layer.block_sparse_moe;p=Plan("dynamic",[0]*32);plans.append(p)
        block.router.register_forward_hook(p.route)
        for j,part in enumerate(("input","output")):
            key=part+"_linear";b=Bank(getattr(block,key).weight,p,j,reader,buf,i);setattr(block,key,b)
            b.register_buffer("alternate",torch.empty_like(b.low));lookup=torch.from_numpy(tables[j]).cuda()
            for e in range(32):
                d,physical,used=reader.load(name_for(i,e,part),3,buf)
                require(d==3 and (physical,used)==projection_bill(part,3),"wrong physical 3-stage prefix")
                raw=torch.from_numpy(buf[:used]).cuda()[None]
                decoded=device_weight(raw,*b.ref[e].shape,3,w6_lookup=lookup)[0]
                cpu=weight(b.ref[e].float().cpu().numpy(),tables[j])
                truth=torch.from_numpy(cpu).to(device=decoded.device,dtype=decoded.dtype)
                require(torch.equal(decoded.view(torch.int16),truth.view(torch.int16)),"packed centroid differs from publisher oracle")
                b.alternate[e].copy_(decoded);elements+=decoded.numel()
            banks.append(b)
        if i%6==5:print("validated layers",i+1,flush=True)
    require(elements==1207959552,"incomplete bit witness")
    save(a.out/"weights.json",dict(interpretation=fit["interpretation"],fit=FIT,manifest=MANIFEST,
                                   matrices=len(banks)*32,elements=elements,exact=True))
    return model,banks,plans

@torch.inference_mode()
def run(a):
    model,banks,plans=build_banks(a)
    for arm in ("midpoint","centroid"):
        if arm=="centroid":
            for b in banks:b.low,b.alternate=b.alternate,b.low
        for label,folder,pin,oldpin in zip("AB",("dev","group-dev"),(DEV,GROUP_DEV),DYNAMIC,strict=True):
            dest=a.out/(arm+"-"+label);dest.mkdir()
            qual=score(model,a.root/folder/"panel.json",dest,pin,64)
            ordered=np.stack([np.concatenate(p.routes) for p in plans],1)
            applied=np.stack([[np.concatenate(z) for z in p.applied] for p in plans],-1)
            require(ordered.shape==(4096,24,8) and applied.shape==(2,4096,24) and np.all(applied==3),"wrong quota")
            for p in plans:p.routes.clear();p.applied[0].clear();p.applied[1].clear()
            if arm=="midpoint":
                old=read(a.root/f"rtn-mixed-v1/dynamic-{label}/result.json",oldpin)
                require(old["quality"]==qual,"legacy dynamic scores changed")
            with (dest/"witness.npz").open("xb") as f:np.savez(f,ordered=ordered,applied=applied)
            save(dest/"receipt.json",dict(arm=arm,panel=pin,quality=qual,fit=FIT,manifest=MANIFEST,
                 witness=sha256_file(dest/"witness.npz"),weights=sha256_file(a.out/"weights.json")))
            print(arm,label,"complete",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","root","lib","fit","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
