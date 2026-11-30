"""Isolated batch-1 replay of 32 real down projections. No model or KV in this client."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from anchor_device import Fused
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_native import CompactReader
from harpq.anchor_residency import sizes
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from qswap_wire import GPU,MANIFEST,CRC,write

PACKED={"wiki":"553098fedd6eefcd8dfbb9ec448319b600a8923840b81531e137020d4d11466d",
        "play":"ce36b06b6ca17689ebfab830ce1ea5d17a8b3635512eaf2f7eb59c4f80c21b5a"}
CUDA="e96500ce029fc3181341680f3955010864aea2adf3d644c940eb79c02595840f"
R,C=4096,14336

class Host:
    def __init__(self,path):
        lib=ct.CDLL(str(path));self.lib=lib
        p,s,i=ct.c_void_p,ct.c_size_t,ct.c_int
        lib.hq_host_repack.argtypes=[p,s,p,s,i,i,i];lib.hq_host_dot.argtypes=[p,s,p,s,p,s,i,i,i]
        if lib.hq_host_simd()!=1:raise RuntimeError("AVX512 build required on evidence host")

    def repack(self,b,w,d):
        if self.lib.hq_host_repack(b.data_ptr(),b.numel(),w.data_ptr(),w.numel(),R,C,d):
            raise ValueError("repack failed")

    def dot(self,w,x,y,d):
        if self.lib.hq_host_dot(w.data_ptr(),w.numel(),x.data_ptr(),C,y.data_ptr(),R,R,C,d):
            raise ValueError("host dot failed")

@torch.inference_mode()
def run(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);cg=cgroup(4)
    torch.set_num_threads(8)
    if os.environ.get("OMP_NUM_THREADS")!="8":raise RuntimeError("explicit host thread count required")
    if sha256_file(a.kernel)!=CUDA or sha256_file(a.crc)!=CRC:raise ValueError("library identity")
    capture=json.loads(bound_bytes(a.capture/"result.json",a.pin,65536));xs={};ys={}
    for k,h in PACKED.items():
        v=capture["panels"][k]
        if v["archive"]!=h or sha256_file(a.capture/(k+".npz"))!=h:raise ValueError("changed full-model witness")
        f=a.capture/(k+"-down.npz")
        if sha256_file(f)!=v["down"]:raise ValueError("changed boundaries")
        with np.load(f,allow_pickle=False) as z:
            x,y=z["x"],z["y"]
            if x.shape!=(12,32,C) or y.shape!=(12,32,R) or any(t.dtype!=np.float32 or not np.isfinite(t).all() for t in (x,y)):
                raise ValueError("invalid capture")
            xs[k]=torch.from_numpy(x).cuda();ys[k]=y
    idx=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    keys=[f"model.layers.{i}.mlp.down_proj" for i in range(32)];ds=[4 if i in (1,24,29,30) else 3 for i in range(32)]
    idx={k:idx[k] for k in keys}
    if any(v["shape"]!=[R,C] for v in idx.values()):raise ValueError("unexpected projection")
    reader=CompactReader(a.packs,idx,checksum=native_checksum(a.crc),auth_workers=4)
    stage=torch.empty(reader.max_payload,dtype=torch.uint8,pin_memory=True)
    dev=torch.empty_like(stage,device="cuda");op=Fused(a.kernel);host=Host(a.host)
    weights=[];cost=[];read=0
    try:
        for n,d in zip(keys,ds,strict=True):
            got,physical,nbytes=reader.load(n,d,stage.numpy());read+=physical
            if got!=d or (physical,nbytes)!=sizes(idx[n],d):raise ValueError("partial weight admission")
            w=torch.empty(nbytes,dtype=torch.uint8,pin_memory=a.arm=="pinned");b=stage[:nbytes]
            start=time.perf_counter_ns()
            if a.arm=="host":host.repack(b,w,d)
            else:w.copy_(b)
            cost.append(time.perf_counter_ns()-start);weights.append(w)
    finally:reader.close()
    total=sum(w.numel() for w in weights)
    if total!=1497366528:raise ValueError("wrong weight residency")
    xin=torch.empty(C,dtype=torch.float32,pin_memory=True);yout=torch.empty(R,dtype=torch.float32,pin_memory=True)
    def sweep(k,t):
        result=[];up=down=0
        torch.cuda.synchronize();start=time.perf_counter_ns()
        for i,(w,d) in enumerate(zip(weights,ds,strict=True)):
            x=xs[k][t,i]
            if a.arm=="host":
                xin.copy_(x,non_blocking=True);torch.cuda.current_stream().synchronize();down+=C*4
                host.dot(w,xin,yout,d);y=yout.to(device="cuda",non_blocking=True);up+=R*4
            else:
                b=w
                if a.arm=="staged":
                    b=stage[:w.numel()];b.copy_(w)
                g=dev[:b.numel()];g.copy_(b,non_blocking=True);up+=b.numel()
                y=op(g,x.reshape(1,1,C),R,C,d)
            torch.cuda.current_stream().synchronize();result.append(y.view(R))
        wall=time.perf_counter_ns()-start
        v=torch.stack(result).cpu().numpy();ref=ys[k][t];delta=v.astype("f8")-ref
        errs=np.max(np.abs(delta),axis=1);relative=np.linalg.norm(delta,axis=1)/np.maximum(np.linalg.norm(ref.astype("f8"),axis=1),1e-30)
        scaled=errs/np.maximum(1,np.max(np.abs(ref),axis=1))
        if not np.isfinite(v).all() or relative.max()>1e-5 or scaled.max()>2e-4:raise ValueError("numerical gate failed")
        if a.arm!="host" and not np.array_equal(v.view("u4"),ref.view("u4")):raise ValueError("GPU bits differ")
        return dict(ns=wall,h2d=up,d2h=down,relative=float(relative.max()),max_abs=float(errs.max()),scaled=float(scaled.max()))
    order=list(PACKED) if not a.rep else list(reversed(PACKED))
    for k in order:sweep(k,0)
    panels={k:[sweep(k,t) for t in range(12)] for k in order}
    write(a.out,dict(gpu=GPU,idle=idle,arm=a.arm,rep=a.rep,threads=torch.get_num_threads(),capture=a.pin,
        manifest=MANIFEST,kernel=CUDA,host_lib=sha256_file(a.host),weight_bytes=total,admission_read=read,
        fill_ns=cost,panels=panels,host_peak=int((cg/"memory.peak").read_text()),host_cap=int((cg/"memory.max").read_text()),
        swap_cap=int((cg/"memory.swap.max").read_text()),events=dict((k,int(v)) for k,v in
        (s.split() for s in (cg/"memory.events").read_text().splitlines())),gpu_peak=torch.cuda.max_memory_reserved()))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("packs","capture","crc","kernel","host","out"):p.add_argument(n,type=Path)
    p.add_argument("pin");p.add_argument("arm",choices=("staged","pinned","host"));p.add_argument("rep",type=int,choices=(0,1))
    with wsl.gpu_lock(GPU):run(p.parse_args())
