"""Capture reference device kernel names, never infer arithmetic parity from a name."""
import argparse
import json
import os
from pathlib import Path

from audit_marian_bands import GPU, require
from harpq.granite_vendor_witness import cases, operands
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask

PINS=("2abdab29bb94175c9e4e2a57ab5215a9a5b6959da309b204a39a26733566200c",
      "5766934acc5af8956ff448b2591aec3a8859fc39e02c940d1ce0ee4044d9b8da",
      "2058d65b04dafc4870d5c90f0a9c7741beff9f7ee9314782ebec1a66895b61ad")


def inspect(d):
    import torch
    files=(d/"golden/operands",d/"golden/reference",d/"result.json")
    require(tuple(map(sha256_file,files))==PINS and os.environ.get("CUDA_VISIBLE_DEVICES")==GPU,"panel or mask")
    info={}
    with gpu_lock(GPU),files[0].open("rb") as src,files[1].open("rb") as gold:
        idle=check_idle(GPU);verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
        for n,rep,q,k,g,v in operands(src,cases(late64=True)):
            expected=[gold.read(2*16*m) for m in (n,64)]
            if rep!=4:continue
            q,k,g,v=[torch.from_numpy(a.copy()).view(torch.bfloat16).cuda() for a in (q,k,g,v)]
            result={}
            for (op,left,right),want in zip((("qk",q,k.transpose(-2,-1)),("av",g,v)),expected,strict=True):
                warm=left@right;torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
                    out=left@right;torch.cuda.synchronize()
                names=[e.name for e in p.events() if e.device_type==torch.autograd.DeviceType.CUDA]
                require(names and out.view(torch.uint16).cpu().numpy().tobytes()==want and
                        torch.equal(warm,out),"missing device events or profiled output changed")
                result[op]=names
            info[str(n)]=result
        require(not gold.read(1) and len(info)==33,"incomplete reference")
    return dict(source=PINS[-1],idle=idle,torch=str(torch.__version__),case=4,kernels=info,timing=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    print(json.dumps(inspect(p.parse_args().study),sort_keys=True,allow_nan=False))
