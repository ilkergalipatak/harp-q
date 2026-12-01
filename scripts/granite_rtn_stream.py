"""Selected-only GPU execution of authenticated group32 prefixes; no original weights mounted."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,GraniteMoeConfig
from audit_granite_control import GPU,read,require
from granite_interval_dev import GROUP_DEV
from granite_progressive_run import from_reader,greedy
from granite_selected_cal import start
from granite_selected_run import Plan,SelectedPacked
from harpq import granite_rtn_wire as wire
from harpq.granite_progressive import BF16_INDEX,CRC_LIB,name_for
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from prepare_marian_bands import save

MANIFEST="6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f"


def device_weight(raw,rows,cols,depth,*,w6_lookup=None):
    require(raw.ndim==2 and raw.dtype==torch.uint8 and raw.is_cuda and depth in range(1,5)
            and rows>0 and rows%128==0,"invalid compact CUDA prefix")
    n=len(raw); stripes=rows//128
    widths=[wire.length(cols,s) for s in range(depth)]
    require(raw.shape[1]==sum(widths)*stripes,"unexpected compact transfer size")
    stages=[s.reshape(n,stripes,b) for s,b in zip(raw.split([b*stripes for b in widths],dim=1),widths,strict=True)]
    scale=stages[0][:,:,:8*cols].contiguous().view(torch.float16).float().reshape(n,-1,1)
    shifts=torch.tensor([0,2,4,6],device=raw.device,dtype=torch.uint8)
    def digits(v):return ((v[...,None]>>shifts)&3).reshape(n,-1,32)
    hi=digits(stages[0][:,:,8*cols:]);mag=hi&1
    for raw_suffix in stages[1:]:mag=mag*4+digits(raw_suffix)
    width=4**(4-depth)
    if w6_lookup is None:levels=mag.float()*width+(width-1)*.5
    else:
        require(depth==3 and w6_lookup.shape==(32,) and w6_lookup.dtype==torch.float16
                and w6_lookup.device==raw.device,"W6-only explicit lookup required")
        levels=w6_lookup[mag.long()].float()
    return (torch.where(hi>=2,-scale,scale)*levels).reshape(n,rows,cols).bfloat16()


class RtnPacked(SelectedPacked):
    decode_weight=staticmethod(device_weight)


def open_reader(manifest,pack,lib):
    m=read(manifest,MANIFEST)
    require(m["codec"]==wire.MAGIC.decode() and m["original"]==BF16_INDEX and sha256_file(lib)==CRC_LIB,
            "invalid group32 codec, source or CRC library")
    names={name_for(i,e,p) for i in range(24) for e in range(32) for p in ("input","output")}
    require(set(m["matrices"])==names,"incomplete expert inventory")
    return m,wire.Reader(pack,m["matrices"],checksum=native_checksum(lib))


def packet_model(core,manifest,pack,lib,arm,counts):
    m,reader=open_reader(manifest,pack,lib)
    require(sha256_file(core/"shared.pt")==m["shared"],"shared core mismatch")
    cfg=GraniteMoeConfig.from_pretrained(core,local_files_only=True);cfg._attn_implementation="eager"
    model=from_reader(cfg,core,reader,3);plans=[]
    for i,layer in enumerate(model.model.layers):
        block=layer.block_sparse_moe;plan=Plan(arm,counts[i]);plans.append(plan)
        block.router.register_forward_hook(plan.route)
        for j,k in enumerate(("input_linear","output_linear")):setattr(block,k,RtnPacked(getattr(block,k),plan,j))
    return model,plans


@torch.inference_mode()
def run(a):
    start(a.core,packed=True)
    fit=read(a.fit,a.fit_pin)
    require((fit["panel"],fit["arm"],fit["mode"],fit["gpu"])==(GROUP_DEV,"w6","quality",GPU),"incorrect fit")
    model,plans=packet_model(a.core,a.manifest,a.pack,a.lib,a.arm,fit["counts"])
    tok=AutoTokenizer.from_pretrained(a.core,local_files_only=True,trust_remote_code=False)
    res=greedy(model,tok,"stream",a.out)
    with (a.out/"witness.npz").open("xb") as f:
        np.savez(f,ordered=np.stack([np.concatenate(p.routes) for p in plans],1),
                 applied=np.stack([[np.concatenate(v) for v in p.applied] for p in plans],-1))
    res.update(witness=sha256_file(a.out/"witness.npz"),arm=a.arm,fit=a.fit_pin,mode="stream",gpu=GPU,
               codec=wire.MAGIC.decode(),manifest=MANIFEST,resident_params=sum(p.numel() for p in model.parameters()))
    save(a.out/"result.json",res);print(sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("arm",choices=("static","dynamic"))
    for k in ("core","manifest","pack","lib","fit"):p.add_argument(k,type=Path)
    p.add_argument("fit_pin");p.add_argument("out",type=Path);run(p.parse_args())
