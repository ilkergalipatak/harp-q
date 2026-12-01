"""Exercise native grouped causal attention continuously through key 64, not the whole model."""
import argparse
import ctypes
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from harpq.integrity import sha256_file

SEEDS=(620454,620455)


def audit_bits(ref,got,rows,*,control=False):
    totals={key:{} for key in ("early","late")};first=None
    for seed,stream,n in rows:
        counts=(("prob",16*n),) if control else (("q",1024),("k",512),("qk",16*n),("prob",16*n),("ctx",1024))
        for name,count in counts:
            a,b=ref.read(2*count),got.read(2*count)
            if min(len(a),len(b))!=2*count:raise ValueError("short causal observation")
            bad=np.flatnonzero(np.frombuffer(a,"<u2")!=np.frombuffer(b,"<u2"))
            both=totals["early" if n<=32 else "late"].setdefault(name,[0,0])
            both[0]+=len(bad);both[1]+=count
            if len(bad) and first is None:first=[seed,stream,n,name,int(bad[0])]
    if ref.read(1) or got.read(1):raise ValueError("trailing causal observation")
    return dict(**totals,first=first)


def report(d):
    panels={}
    for seed in SEEDS:
        rows=[(seed,i,n) for i in range(4) for n in range(1,65)]
        with ExitStack() as stack:
            def source(f):return stack.enter_context((d/f"{seed}-{f}.u16").open("rb"))
            real=audit_bits(source("ref"),source("native"),rows)
            negative=audit_bits(source("p-ref"),source("legacy"),rows,control=True)
        panels[str(seed)]=dict(chain=real,control=negative)
    return dict(exact=all(p["chain"]["first"] is None for p in panels.values()),
                sensitive=all(p["control"]["late"]["prob"][0]>0 for p in panels.values()),
                panels=panels,full_model=False,capped=False)


def generate(d,lib):
    import torch
    from audit_marian_bands import GPU
    from harpq.mixtral_wsl import check_idle,gpu_lock,verify_cuda_mask
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU:raise ValueError("GPU 0 mask required")
    with gpu_lock(GPU):
        verify_cuda_mask(GPU)
        with (d/"idle.json").open("x") as f:json.dump(check_idle(GPU),f,sort_keys=True)
        if torch.cuda.device_count()!=1 or torch.cuda.current_stream()!=torch.cuda.default_stream():
            raise ValueError("requires a single GPU and default stream")
        torch.use_deterministic_algorithms(True)
        worker=ctypes.CDLL(str(lib.resolve())).granite_causal_step
        worker.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*7;worker.restype=ctypes.c_int
        inv=1/(1500000**(torch.arange(0,64,2).float()/64))
        theta=torch.arange(64,device="cuda")[:,None]*inv.cuda()[None,:]
        cs=theta.cos().bfloat16()[:,None,:];sn=theta.sin().bfloat16()[:,None,:]
        def rotate(x):
            a,b=x.chunk(2,-1)
            return torch.cat((a*cs-b*sn,b*cs+a*sn),dim=-1)
        def emit(f,x):
            f.write(x.contiguous().view(torch.uint16).cpu().numpy().astype("<u2",copy=False).tobytes())
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            with ExitStack() as stack:
                files={k:stack.enter_context((d/f"{seed}-{k}.u16").open("xb")) for k in ("ref","native","p-ref","legacy")}
                for i in range(4):
                    def inputs(heads):
                        x=rng.standard_normal((64,heads,64),dtype=np.float32)*(1,4,.125,2)[i]
                        if i==3:x[...,32:]=-x[...,:32]
                        return torch.from_numpy(x).to("cuda",torch.bfloat16)
                    q,k,v=inputs(16),inputs(8),inputs(8)
                    rq,rk=rotate(q),rotate(k)
                    nk=k.clone()
                    for n in range(1,65):
                        t=n-1
                        def packed(x):
                            return x[:n].repeat_interleave(2,1).transpose(0,1).contiguous()[None]
                        raw=rq[t][None,:,None,:]@packed(rk).transpose(-1,-2)
                        prob=(raw/64).float().softmax(-1).bfloat16()
                        ctx=prob@packed(v)
                        nq=q[t].clone(); args=[torch.empty_like(raw) for _ in range(3)]
                        nr,npb,ctl=args;nc=torch.empty_like(ctx)
                        rc=worker(n,*(x.data_ptr() for x in (nq,nk,v,nr,npb,nc,ctl)))
                        if rc:raise RuntimeError(f"CUDA launch: {rc}")
                        for x in (rq[t],rk[t],raw,prob,ctx):emit(files["ref"],x)
                        for x in (nq,nk[t],nr,npb,nc):emit(files["native"],x)
                        emit(files["p-ref"],prob);emit(files["legacy"],ctl)
        with (d/"environment.json").open("x") as f:
            json.dump(dict(seeds=SEEDS,torch=torch.__version__,cuda=torch.version.cuda,
                           gpu=torch.cuda.get_device_name(),binary=sha256_file(lib)),f,sort_keys=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("--generate",type=Path)
    a=p.parse_args()
    if a.generate:generate(a.study,a.generate)
    print(json.dumps(report(a.study),sort_keys=True,allow_nan=False))
