"""Replay exact warmed transfer geometries on synthetic, already available host bytes; no model or disk timed."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch
from audit_original_k_requests import PRIMARY
from audit_k_tail import MANIFEST,bounded,GPU
from harpq import mixtral_wsl as wsl
from harpq.k_anchor import WIDTH
from k_transfer_device import TransferPair
from run_k_cache import Monitor


def geometries(prior,manifest,g):
    old=bounded(prior/"audit.json",PRIMARY)
    tag=f"r0-common-{g}-ahead"
    s=bounded(prior/"out"/tag/"run.json",old["cases"][tag]["raw"])["steps"][1]
    idx=bounded(manifest,MANIFEST)["index"]
    groups=[]
    for (n,d,_,h),source in zip(s["traffic"],s["sources"],strict=True):
        if source=="gpu":
            if h:raise ValueError("spurious device transfer")
            continue
        r,c=idx[n]["shape"];widths=WIDTH[idx[n]["kind"]]
        sizes=tuple(r*c//256*w for w in widths)
        if d!=len(widths) or sum(sizes)!=h:raise ValueError("transfer shape mismatch")
        groups.append((widths,sizes))
    return groups


@torch.inference_mode()
def measure(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);mon=Monitor(a.gib)
    seq=geometries(a.prior,a.manifest,a.gib);cap=max(sum(s) for _,s in seq)
    ring=TransferPair(cap)
    pinned=torch.empty(cap,dtype=torch.uint8,pin_memory=True);pinned.fill_(153)
    dev=torch.empty(cap,dtype=torch.uint8,device="cuda")
    rng=np.random.default_rng(620351)
    bank={s:[rng.integers(256,size=n,dtype="u1").tobytes() for n in s] for _,s in sorted(set(seq))}
    def one(mode):
        torch.cuda.synchronize();t=perf_counter_ns()
        for widths,sizes in seq:
            if mode=="pageable":
                planes=[torch.from_numpy(np.frombuffer(p,"u1").copy()).cuda() for p in bank[sizes]]
                del planes
            elif mode=="ceiling":
                n=sum(sizes);dev[:n].copy_(pinned[:n],non_blocking=True)
            else:
                ring.upload(bank[sizes],widths);ring.release()
                if mode=="serial":torch.cuda.synchronize()
        torch.cuda.synchronize();return perf_counter_ns()-t
    for widths,s in sorted(set(seq)):
        planes=ring.upload(bank[s],widths)
        if [v.cpu().numpy().tobytes() for v in planes]!=bank[s]:raise ValueError("incorrect transferred bytes")
        ring.release()
    modes=("pageable","serial","pair","ceiling")
    try:
        for m in modes:one(m)
        rows=[(m,one(m)) for rep in range(4) for m in modes[rep:]+modes[:rep]]
    finally:ring.close()
    result=dict(gib=a.gib,gpu=GPU,idle=idle,source=PRIMARY,bytes=sum(sum(s) for _,s in seq),calls=len(seq),
                stages=sum(len(s) for _,s in seq),shape_counts=sorted(Counter(s for _,s in seq).items()),
                capacity=cap,raw=rows,scope=mon.scope(),warmups=1)
    with a.out.open("x") as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print(a.gib,{m:round(float(np.median([v for k,v in rows if k==m]))/1e6,2) for m in modes},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("prior","manifest","out"):p.add_argument(n,type=Path)
    p.add_argument("gib",type=int,choices=(2,4));a=p.parse_args()
    with wsl.gpu_lock(GPU):measure(a)
