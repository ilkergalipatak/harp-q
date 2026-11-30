"""Exploratory, constant-byte subframe ceiling; no sparse reader or latency claim."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear,silu
from qgroup_study import GPU, MANIFEST, PINS, CRC, boundary, name, rank, weights, write
from harpq import mixtral_wsl as wsl
from harpq.qgroup import page_budget
from harpq.lazy_experts import bound_bytes
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum

LAYOUT="c9fe56283fbf3694fe08b1d228bb0958dbac38bb40143bd20212b6c371aaf7a8"
WIDTHS=(1,2,4,8,16,32,64,128)


def run(a):
    ids=np.load(BytesIO(bound_bytes(a.panel,PINS[a.arm],65536)),allow_pickle=False)
    if sha256_file(a.crc)!=CRC or ids.shape!=((32 if a.arm=="fit" else 64),65):
        raise ValueError("different study")
    crc=native_checksum(a.crc)
    index=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    layout=json.loads(bound_bytes(a.layout/"layout.json",LAYOUT,65536))
    cal=None if a.arm=="fit" else json.loads(bound_bytes(a.static,a.static_sha,65536))
    if cal is not None and (cal["layout"]!=LAYOUT or cal["panel"]!=PINS["fit"]):
        raise ValueError("wrong static")
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU); wsl.verify_cuda_mask(GPU)
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
        x,ctx=boundary(a,index,crc,ids)
        gate=weights(a.layout,layout["matrices"]["gate"],"gate",[2],crc)[2]
        up=weights(a.layout,layout["matrices"]["up"],"up",[2,3],crc)
        energy=torch.zeros(14336,device="cuda",dtype=torch.float64)
        raw={str(width):[] for width in WIDTHS}
        for w in x:
            g=silu(linear(w,gate))
            signal=g.double().square()
            # No up values or test losses enter the causal choices.
            choices={n:rank(signal.reshape(64,-1,n).sum(-1),page_budget(n)[1])
                     for n in WIDTHS} if cal is not None else {}
            err=((g*linear(w,up[3])).double()-(g*linear(w,up[2])).double()).square()
            if cal is None:
                energy+=err.sum(0)
                continue
            total=err.sum().item()
            for n in WIDTHS:
                e=err.reshape(64,-1,n).sum(-1);k=page_budget(n)[1]
                static=cal["static"][str(n)]
                if len(static)!=k or len(set(static))!=k or min(static)<0 or max(static)>=e.shape[1]:
                    raise ValueError("wrong fit allocation")
                raw[str(n)].append([total,e.gather(1,choices[n]).sum().item(),e[:,static].sum().item(),
                                    e.topk(k).values.sum().item()])
        if cal is None:
            write(a.out/"static.json",dict(layout=LAYOUT,panel=PINS["fit"],static={
                n:rank(energy.reshape(-1,n).sum(1),page_budget(n)[1]).tolist() for n in WIDTHS}))
            body=dict(static=sha256_file(a.out/"static.json"))
        else:
            write(a.out/"windows.json",raw)
            body=dict(windows=sha256_file(a.out/"windows.json"),static=a.static_sha)
    write(a.out/"result.json",dict(**body,arm=a.arm,panel=PINS[a.arm],layout=LAYOUT,
                                   gpu=GPU,idle=idle,ctx=ctx,sparse_reads=False))
    print(a.arm,sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=PINS)
    for k in ("model","packs","crc","panel","out","layout"):
        p.add_argument(k,type=Path)
    p.add_argument("--static",type=Path);p.add_argument("--static-sha")
    run(p.parse_args())
