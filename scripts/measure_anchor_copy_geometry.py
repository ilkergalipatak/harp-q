"""Diagnostic only: immutable pinned source, exact warm Mistral H2D order, no file I/O or kernels timed."""
import argparse,json
from collections import Counter
from pathlib import Path
from time import monotonic_ns
import numpy as np
import torch
from audit_anchor_confirmation import GPU,MANIFEST
from audit_anchor_fence import PRIOR
from budget_scope import cgroup
from harpq.anchor_fence_grade import upload_sequence
from harpq.anchor_residency import choose_slots
from harpq.lazy_experts import bound_bytes
from harpq import mixtral_wsl as wsl
from score_mistral_anchor import anchor_skeleton


@torch.inference_mode()
def run(a):
    group=cgroup(2);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    old=json.loads(bound_bytes(a.prior,PRIOR,65536));sha=old['placement']
    idx=json.loads(bound_bytes(a.manifest,MANIFEST,1<<20))['matrices']
    plan=dict(zip(sorted(idx),bound_bytes(a.table,sha,224),strict=True))
    net,_,order,_,_=anchor_skeleton(idx,None);del net
    sequences=[upload_sequence(idx,plan,choose_slots(idx,plan,512<<20,m<<20),order) for m in (384,2304)]
    seq=sequences[0]
    if sequences[1]!=seq or (len(seq),sum(seq))!=(197,4807000064):raise ValueError('geometry changed')
    size=max(seq);host=torch.empty(size,dtype=torch.uint8,pin_memory=True);source=host.numpy()
    source.reshape(-1,256)[:]=np.arange(256,dtype=np.uint8)
    dev=torch.empty(size,dtype=torch.uint8,device='cuda')
    # Check actual bytes and untouched suffix per distinct extent, outside clocks.
    for n in sorted(set(seq)):
        dev.fill_(77);dev[:n].copy_(host[:n],non_blocking=True);actual=dev.cpu().numpy()
        if not np.array_equal(actual[:n],source[:n]) or not (actual[n:]==77).all():raise ValueError('copy or guard changed')
    views=[(dev[:n],host[:n]) for n in seq]
    def one(batch):
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize();t=monotonic_ns();start.record()
        for dst,src in views:dst.copy_(src,non_blocking=batch)
        end.record();end.synchronize();wall=monotonic_ns()-t
        return dict(queued=batch,wall_ns=wall,stream_ms=start.elapsed_time(end))
    for mode in (False,True):one(mode)
    trials=[one(mode) for mode in (False,True,True,False,False,True)]
    out=dict(gpu=GPU,idle=idle,scope=group.name,peak=int((group/'memory.peak').read_text()),
             events=(group/'memory.events').read_text(),host_limit=int((group/'memory.max').read_text()),
             swap=int((group/'memory.swap.max').read_text()),table=sha,prior=PRIOR,sequence=seq,
             histogram=dict(Counter(seq)),trials=trials,guards=sorted(set(seq)),warmup_per_mode=1)
    with a.out.open('x') as f:json.dump(out,f,sort_keys=True,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('prior','manifest','table','out'):p.add_argument(s,type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
