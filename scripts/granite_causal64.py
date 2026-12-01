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
FRESH=(620456,620457)
ORIGINAL_REFS=("de377fd49f53a1c5768047b533e8df9ea87ad70e8971434b0dea334a2c6b8305",
               "a9e956a2c3ed865652f8aeb59e06df3142c1662d7ce3add695a676ad93bf51f2")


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


def repair_exact(panels,coefficient_errors):
    return (set(panels)=={str(s) for s in (*SEEDS,*FRESH)} and coefficient_errors==0 and
            all(p["chain"]["first"] is None and p["control"]["early"]["prob"][0]==0 and
                p["control"]["late"]["prob"][0]>0 for p in panels.values()))


def report(d,*,repair=False):
    panels={}
    seeds=SEEDS+FRESH if repair else SEEDS
    for seed in seeds:
        rows=[(seed,i,n) for i in range(4) for n in range(1,65)]
        with ExitStack() as stack:
            def source(f):return stack.enter_context((d/f"{seed}-{f}.u16").open("rb"))
            real=audit_bits(source("ref"),source("native"),rows)
            negative=audit_bits(source("p-ref"),source("legacy"),rows,control=True)
        panels[str(seed)]=dict(chain=real,control=negative)
    result=dict(exact=all(p["chain"]["first"] is None for p in panels.values()),
                sensitive=all(p["control"]["late"]["prob"][0]>0 for p in panels.values()),
                panels=panels,full_model=False,capped=False)
    if repair:
        hashes=[sha256_file(d/f"{s}-ref.u16") for s in seeds]
        if tuple(hashes[:2])!=ORIGINAL_REFS or len(set(hashes))!=4:raise ValueError("original/fresh identity")
        a,b=(np.fromfile(d/f"basis-{name}.u16","<u2") for name in ("ref","native"))
        if a.size!=4096 or b.size!=4096:raise ValueError("invalid coefficient roster")
        errors=int((a!=b).sum());result.update(basis_errors=errors,basis_words=4096,
            admitted=repair_exact(panels,errors),references=hashes)
    return result


def generate(d,lib,*,repair=False):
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
        seeds=SEEDS+FRESH if repair else SEEDS
        if repair:
            def zeros(*dims):return torch.zeros(dims,device="cuda",dtype=torch.bfloat16)
            kb= zeros(64,8,64); vb=torch.zeros_like(kb)
            with (d/"basis-native.u16").open("xb") as got,(d/"basis-ref.u16").open("xb") as want:
                for n in range(1,65):
                    qb=zeros(16,64);qb[:,:32]=1;buffers=[zeros(16,n) for _ in range(3)]
                    r,p,c=buffers;ctx=zeros(16,64)
                    if worker(n,*(x.data_ptr() for x in (qb,kb,vb,r,p,ctx,c))):raise RuntimeError("basis CUDA")
                    emit(got,torch.stack((qb[0,:32],qb[0,32:]),-1))
                    emit(want,torch.stack((cs[n-1,0],sn[n-1,0]),-1))
        for seed in seeds:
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
                    nk=torch.full_like(k,float("nan")) if repair else k.clone()
                    nv=torch.full_like(v,float("nan")) if repair else v
                    for n in range(1,65):
                        t=n-1
                        if repair:
                            nk[t].copy_(k[t]);nv[t].copy_(v[t])
                        def packed(x):
                            return x[:n].repeat_interleave(2,1).transpose(0,1).contiguous()[None]
                        raw=rq[t][None,:,None,:]@packed(rk).transpose(-1,-2)
                        prob=(raw/64).float().softmax(-1).bfloat16()
                        ctx=prob@packed(v)
                        nq=q[t].clone(); args=[torch.empty_like(raw) for _ in range(3)]
                        nr,npb,ctl=args;nc=torch.empty_like(ctx)
                        rc=worker(n,*(x.data_ptr() for x in (nq,nk,nv,nr,npb,nc,ctl)))
                        if rc:raise RuntimeError(f"CUDA launch: {rc}")
                        for x in (rq[t],rk[t],raw,prob,ctx):emit(files["ref"],x)
                        for x in (nq,nk[t],nr,npb,nc):emit(files["native"],x)
                        emit(files["p-ref"],prob);emit(files["legacy"],ctl)
        with (d/"environment.json").open("x") as f:
            json.dump(dict(seeds=seeds,torch=torch.__version__,cuda=torch.version.cuda,
                           gpu=torch.cuda.get_device_name(),binary=sha256_file(lib)),f,sort_keys=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("--generate",type=Path)
    p.add_argument("--repair",action="store_true");a=p.parse_args()
    if a.generate:generate(a.study,a.generate,repair=a.repair)
    print(json.dumps(report(a.study,repair=a.repair),sort_keys=True,allow_nan=False))
