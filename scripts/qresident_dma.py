"""Price only the ready-pinned transfers matching one warm row-placement forward."""
from argparse import ArgumentParser
import json
from pathlib import Path
import statistics
import time
from audit_qcompact import require,GPU,MANIFEST,PKG
from audit_qresident import layout
from harpq.anchor_residency import choose_slots,expected_step
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROJECTIONS
from harpq import mixtral_wsl as wsl
from harpq.qcompact import K
from harpq.qresident import capacity,dma_plan,WIDTH

def geometry(anchor,swap):
    idx,plan=layout(anchor,swap)
    order=[f"model.layers.{i}.{n}" for i in range(32) for n in PROJECTIONS]
    cases={}
    for b in ("small","large"):
        slots=choose_slots(idx,plan,*capacity(b,"row")[:2]);_,h2d=expected_step(idx,plan,slots,True)
        for extra in (False,True):
            seq=dma_plan(idx,plan,slots,order,extra)
            require(sum(seq)==h2d+(32*K*4096+WIDTH)*extra)
            cases[b+("-all" if extra else "-base")]=seq
    return cases

def run(a):
    import torch
    samples=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);cases=geometry(a.anchor,a.swap)
    maximum=max(max(x) for x in cases.values());src=torch.empty((4,maximum),dtype=torch.uint8,pin_memory=True)
    dst=torch.empty_like(src[0],device="cuda")
    for i in range(4):src[i].fill_(17+i)
    # Views are prepared outside the clock; all source bytes are ready and pinned.
    views={k:[(dst[:n],src[i%4,:n]) for i,n in enumerate(seq)] for k,seq in cases.items()}
    def copy(k):
        start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2));torch.cuda.synchronize()
        t=time.perf_counter_ns();start.record()
        for d,s in views[k]:d.copy_(s,non_blocking=True)
        end.record();end.synchronize();wall=time.perf_counter_ns()-t
        if dst[0].item()!=17+(len(cases[k])-1)%4:raise RuntimeError("DMA destination")
        return [wall,round(start.elapsed_time(end)*1e6)]
    order=list(cases);raw={k:[] for k in order}
    for j in range(14):
        for k in (order if j%2==0 else order[::-1]):
            sample=copy(k)
            if j>=2:raw[k].append(sample)
    rec=dict(gpu=GPU,idle=samples,manifest=MANIFEST,package=PKG,
        cases={k:dict(reads=v,ns=raw[k],median_wall_ms=statistics.median(x[0] for x in raw[k])/1e6,
                      median_device_ms=statistics.median(x[1] for x in raw[k])/1e6) for k,v in cases.items()})
    with a.out.open("x") as f:json.dump(rec,f,sort_keys=True,allow_nan=False)
    print(sha256_file(a.out))

if __name__=="__main__":
    import torch
    p=ArgumentParser(description=__doc__)
    for k in ("anchor","swap","out"):p.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU),torch.inference_mode():run(p.parse_args())
