"""Independent dense witness and sequential single-token storage/GPU endpoint."""
import argparse
import fcntl
from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import linear,silu

from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.qleaf import LeafIndex,open_pages
from harpq.qregion import MODES,RegionCache,RegionState
from qleaf_io_clock import PROOF,PINS
from qleaf_read import base_state
from qleaf_study import name,weights,rank,K,LAYOUT
from qgroup_study import MANIFEST,CRC,GPU,write

ORDERS=tuple(permutations(range(3)))
WINDOWS=tuple(range(0,64,8))
STEPS=tuple(range(48,64))
FIELDS=("wall_ns","fetch_ns","file","calls","hits","checked","kept","band")


def tensor(path,pin,limit):
    return np.load(BytesIO(bound_bytes(path,pin,limit)),allow_pickle=False)


def save(path,**items):
    with path.open("xb") as f:np.savez_compressed(f,**items)
    return sha256_file(path)


def witness(x,gate,down,inv,up):
    outputs=[];choices=[]
    for wi in WINDOWS:
        for t in STEPS:
            w=x[wi,t:t+1];g=silu(linear(w,gate))
            ix=rank(g.double().square().reshape(1,-1,4).sum(2),K)[0].sort().values
            mask=torch.zeros(3584,device="cuda",dtype=torch.bool).scatter_(0,ix,True)
            h=torch.where(mask.repeat_interleave(4),linear(w,up[3]),linear(w,up[2]))*g
            outputs.append(linear(h.index_select(1,inv),down).cpu().numpy()[0])
            choices.append(ix.cpu().numpy().astype("<u2"))
    return np.stack(outputs),np.stack(choices)


def measure(a,x,gate,down,inv,layout,crc,proof):
    if ((a.layout/(name("up")+".2")).exists() or (a.packs/(name("up")+".2")).exists()
            or (a.study/("dense-"+a.arm)/"proof.npz").exists() or not hasattr(os,"preadv")):
        raise ValueError("oracle visible or direct I/O unavailable")
    base,hi,lo,scales,parents=base_state(a,layout,crc)
    cal=a.leaf/"fit-fit"
    idx=LeafIndex(bound_bytes(cal/"catalog.bin",proof["catalog"],proof["table_size"]),proof["catalog"],name("up"),LAYOUT,14336)
    fd=open_pages(cal/"pages.bin",3584)
    if fd is None:raise ValueError("missing physical test leaf")
    direct=bool(fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT)
    if not direct:os.close(fd);raise ValueError("not direct")
    alloc=torch.empty(K*4096+4095,dtype=torch.uint8,pin_memory=True)
    ofs=(-alloc.data_ptr())%4096;host=alloc[ofs:ofs+K*4096].view(K,4096);dest=host.numpy()
    if host.data_ptr()%4096 or not host.is_pinned():raise ValueError("not pinned and aligned")
    dev=torch.empty_like(host,device="cuda");rows4=torch.arange(4,device="cuda")
    shifts=torch.tensor([0,2,4,6],device="cuda",dtype=torch.uint8)
    def digits(code):return ((code[...,None]>>shifts)&3).reshape(-1,4096)
    def verify(i,body):idx.verify(i,parents[i//32],body,crc)
    def read(off,buf):return os.preadv(fd,[buf],off)
    def one(w,cache):
        start=time.perf_counter_ns()
        g=silu(linear(w,gate))
        ix=rank(g.double().square().reshape(1,-1,4).sum(2),K)[0].sort().values
        ids=ix.cpu().numpy()
        tic=time.perf_counter_ns();bill=cache.fetch(ids,dest);fetch=time.perf_counter_ns()-tic
        dev.copy_(host,non_blocking=True)
        rows=(ix[:,None]*4+rows4).flatten()
        h=digits(hi[rows]);low=digits(lo[rows]);z=digits(dev.view(-1,1024)).to(torch.int8)
        val=((h&1)*4+low).float()+torch.where(z>=2,z-4,z).float()/4
        refined=torch.where(h>=2,-1.,1.)*val*scales[rows].repeat_interleave(128,1)
        y=linear(w,base);y[:,rows]=linear(w,refined)
        output=linear((y*g).index_select(1,inv),down)
        torch.cuda.synchronize()
        bill.update(wall_ns=time.perf_counter_ns()-start,fetch_ns=fetch)
        return ids.astype("<u2"),output.cpu().numpy()[0],bill
    bills=np.zeros((8,2,6,3,16,len(FIELDS)),dtype="<i8")
    reference=np.zeros((8,16,4096),dtype="<f4");plans=np.zeros((8,16,K),dtype="<u2")
    try:
        # Same GPU/allocator warm-up for all, using a non-measured window. No cache is carried.
        for m in MODES:
            with RegionCache(RegionState(m,1024),read,verify) as cache:one(x[1,47:48],cache)
        for j,wi in enumerate(WINDOWS):
            for ci in ((0,1) if j%2==0 else (1,0)):
                cap=(4,10)[ci]*256
                for rep,order in enumerate(ORDERS):
                    for ai in order:
                        with RegionCache(RegionState(MODES[ai],cap),read,verify) as cache:
                            for si,t in enumerate(STEPS):
                                ids,y,bill=one(x[wi,t:t+1],cache)
                                if ci==j%2 and rep==0 and ai==0:
                                    reference[j,si]=y;plans[j,si]=ids
                                elif not np.array_equal(reference[j,si],y) or not np.array_equal(plans[j,si],ids):
                                    raise ValueError("arm changed selected IDs or numerical endpoint")
                                bills[j,ci,rep,ai,si]=[bill[k] for k in FIELDS]
            print("completed",a.arm,"window",wi,flush=True)
    finally:os.close(fd)
    return dict(archive=save(a.out/"physical.npz",bills=bills,outputs=reference.reshape(-1,4096),
                             plans=plans.reshape(-1,K)),fields=FIELDS,h2d=dev.numel(),direct=direct,pinned=True,
                parent_count=len(parents),resident_budgets=[4<<20,10<<20],scratch=1<<20,
                peak_gpu_allocated=torch.cuda.max_memory_allocated())


def run(a):
    if sha256_file(a.crc)!=CRC:raise ValueError("wrong CRC library")
    crc=native_checksum(a.crc);proof=json.loads(bound_bytes(a.leaf/"audit.json",PROOF,65536))
    prior=PINS[3+("wiki","play").index(a.arm)]
    rr=json.loads(bound_bytes(a.leaf/("read-"+a.arm)/"result.json",prior,65536))
    cap=json.loads(bound_bytes(a.leaf/("capture-"+a.arm)/"result.json",rr["capture"],65536))
    arr=tensor(a.leaf/("capture-"+a.arm)/"x.npy",cap["hidden"],65<<20)
    if arr.shape!=(64,64,4096) or arr.dtype!=np.float32 or cap["ctx"]["bytes"]!=252706816:raise ValueError("wrong inputs")
    layout=json.loads(bound_bytes(a.layout/"layout.json",LAYOUT,65536))
    index=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
        x=torch.from_numpy(arr).cuda()
        gate=weights(a.layout,layout["matrices"]["gate"],"gate",[2],crc)[2]
        down=weights(a.packs,index[name("down")],"down",[3],crc)[3]
        perm=np.frombuffer(bound_bytes(a.layout/"order.u16",layout["map"],28672),"<u2")
        inv=torch.from_numpy(np.argsort(perm)).cuda()
        if a.mode=="dense":
            up=weights(a.layout,layout["matrices"]["up"],"up",[2,3],crc)
            y,p=witness(x,gate,down,inv,up)
            data=dict(archive=save(a.out/"proof.npz",outputs=y,plans=p))
        else:data=measure(a,x,gate,down,inv,layout,crc,proof)
    write(a.out/"result.json",dict(**data,mode=a.mode,arm=a.arm,proof=PROOF,hidden=cap["hidden"],gpu=GPU,idle=idle))
    print(sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("dense","physical"))
    p.add_argument("arm",choices=("wiki","play"))
    for k in ("study","leaf","packs","layout","crc","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
