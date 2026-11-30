"""Single-position O_DIRECT → pinned RAM → RTX 4090 optional W6 page witness."""
import fcntl
from hashlib import sha256
import os
import time
import numpy as np
import torch
from torch.nn.functional import linear,silu
from harpq.anchor_packets import read_matrix,decode_stripe
from harpq.lazy_experts import bound_bytes
from harpq.qleaf import optional_catalog,open_pages,read_selected
from qleaf_study import name,weights,rank,K,LAYOUT,stage1,get_plan,dump


def base_state(a,layout,crc):
    r,c=14336,4096
    dense=torch.empty((r,c),device="cuda")
    hi,lo=(torch.empty((r,c//4),device="cuda",dtype=torch.uint8) for _ in range(2))
    s=torch.empty((r,c//128),device="cuda",dtype=torch.float32)
    parents=[]
    for row,parts,n in read_matrix(a.layout,name("up"),layout["matrices"]["up"],2,crc):
        if len(parts)!=2:raise ValueError("missing W4 parent")
        parents.append(stage1(parts,row,crc))
        dst=slice(row,row+128)
        s[dst].copy_(torch.from_numpy(np.frombuffer(parts[0],"<f2",count=c).copy().reshape(128,-1)))
        for target,data in ((hi,parts[0][2*c:]),(lo,parts[1])):
            target[dst].copy_(torch.from_numpy(np.frombuffer(data,"u1").copy().reshape(128,-1)))
        dense[dst].copy_(torch.from_numpy(decode_stripe(parts,c)))
    return dense,hi,lo,s,parents


def run(a,x,layout,index,crc,cal,ch):
    if (a.model.exists() or (a.layout/(name("up")+".2")).exists() or
            (a.packs/(name("up")+".2")).exists() or not hasattr(os,"preadv")):
        raise ValueError("dense oracle visible or direct I/O unavailable")
    catalog=optional_catalog(a.fit/"catalog.bin",cal["catalog"],name("up"),LAYOUT,14336)
    gate=weights(a.layout,layout["matrices"]["gate"],"gate",[2],crc)[2]
    down=weights(a.packs,index[name("down")],"down",[3],crc)[3]
    base,hi,lo,s,parents=base_state(a,layout,crc)
    order=np.frombuffer(bound_bytes(a.layout/"order.u16",layout["map"],28672),"<u2")
    inv=torch.from_numpy(np.argsort(order)).cuda()
    rows4=torch.arange(4,device="cuda")
    packed=torch.empty((K*4096+4095,),dtype=torch.uint8,pin_memory=True)
    skip=(-packed.data_ptr())%4096
    host=packed[skip:skip+K*4096];buf=memoryview(host.numpy())
    payload=torch.empty_like(host,device="cuda")
    shifts=torch.tensor([0,2,4,6],device="cuda",dtype=torch.uint8)
    if not host.is_pinned() or host.data_ptr()%4096:raise ValueError("unaligned host buffer")
    def digits(code):return ((code[...,None]>>shifts)&3).reshape(-1,4096)
    planned=get_plan(a,4,ch);result=[];rows_log=[]
    fd=None if catalog is None else open_pages(a.fit/"pages.bin",3584)
    direct=fd is not None and bool(fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT)
    if fd is not None and not direct:
        os.close(fd);raise ValueError("buffered descriptor")
    try:
        for i in range(0,64,8):
            w=x[i,-1:];g=silu(linear(w,gate))
            ix=rank(g.double().square().reshape(1,-1,4).sum(2),K)[0].sort().values
            ids=ix.cpu().numpy().tolist()
            if ids!=sorted(planned[i,-1].tolist()):raise ValueError("live token's page set differs from archive")
            y=linear(w,base)
            if fd is None:
                calls=dt=sent=0
            else:
                start=time.perf_counter_ns()
                calls=read_selected(fd,buf,ids,catalog,parents,crc)
                dt=time.perf_counter_ns()-start
                # Only the admitted raw stage-2 digits cross H2D here, never a dense W6 matrix.
                payload.copy_(host,non_blocking=True)
                selected=(ix[:,None]*4+rows4).flatten()
                h=digits(hi[selected]);low=digits(lo[selected])
                z=digits(payload.view(-1,1024)).to(torch.int8)
                val=((h&1)*4+low).float()+torch.where(z>=2,z-4,z).float()/4
                full=(torch.where(h>=2,-1.,1.)*val)*s[selected].repeat_interleave(128,1)
                y[:,selected]=linear(w,full)
                sent=host.numel()
            out=linear((y*g).index_select(1,inv),down).cpu().numpy()
            result.append(out);rows_log.append(dict(window=i,position=63,selected=K if fd is not None else 0,
                extents=calls,file_bytes=sent,h2d=sent,read_check_ns=dt,
                ids=sha256(np.asarray(ids,dtype="<u2").tobytes()).hexdigest()))
    finally:
        if fd is not None:os.close(fd)
    return dict(rows=rows_log,direct=direct,pinned=True,parent_count=len(parents),catalog=cal["catalog"],
                output=dump(a.out/"actual.f32",result),all_w6_up_visible=False)
