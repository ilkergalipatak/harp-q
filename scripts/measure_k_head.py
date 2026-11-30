"""Isolated GPU head: actual sealed weights, synthetic hidden vectors, no end-to-end speed claim."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np


def compare(got,ref):
    if (got.shape!=(32000,) or ref.shape!=got.shape or not np.isfinite([got,ref]).all()
            or got.argmax()!=ref.argmax() or not np.allclose(got,ref,rtol=.002,atol=.002)):
        raise ValueError("incomplete, non-finite or different vocabulary scores")
    return float(np.abs(got-ref).max())


def measure(a):
    import torch
    from audit_k_tail import MANIFEST, bounded
    from harpq.integrity import sha256_file
    from harpq.k_requests import KERNEL
    from k_anchor_device import Engine
    from k_aux_device import PackedAux
    from k_fused_device import PackedProject
    from run_k_cache import Monitor
    from run_k_fill import native_checksum, LIB, GPU, wsl
    if (sha256_file(a.kernel),sha256_file(a.crc))!=(KERNEL,LIB):raise ValueError("unsealed kernel or CRC")
    with torch.inference_mode(), wsl.gpu_lock(GPU):
        wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU);mon=Monitor(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.use_deterministic_algorithms(True)
        idx=bounded(a.packs/"manifest.json",MANIFEST)["index"]
        key="output.weight";m=idx[key]
        if m["shape"]!=[32000,4096] or m["kind"]!="Q6_K":raise ValueError("wrong output matrix")
        eng=Engine(a.packs,idx,{},native_checksum(a.crc));planes=eng.planes(key,3)
        old=PackedAux(m["kind"],m["shape"],planes,False);fused=PackedProject(a.kernel)
        rng=np.random.default_rng(620361);records=[]
        for i in range(10):
            x=torch.from_numpy(rng.standard_normal(4096).astype("f")).cuda()
            scores={};ns={}
            for name in (("dense","fused") if i%2==0 else ("fused","dense")):
                torch.cuda.synchronize();start=perf_counter_ns()
                y=old(x) if name=="dense" else fused(m["kind"],planes,*m["shape"],x)
                torch.cuda.synchronize();ns[name]=perf_counter_ns()-start
                scores[name]=y.cpu().numpy()
            records.append(dict(ns=ns,max_abs=compare(scores["fused"],scores["dense"]),
                                token=int(scores["fused"].argmax())))
        if old.expanded_rows!=10*32000 or old.peak_rows!=128:raise ValueError("wrong dense control")
        result=dict(gpu=GPU,idle=idle,scope=mon.scope(),kernel=KERNEL,manifest=MANIFEST,seed=620361,
                    warmup_pairs=2,traffic=eng.traffic,records=records,whole_model=False)
        with a.out.open("x") as f:json.dump(result,f,allow_nan=False,sort_keys=True)
        print({n:float(np.median([v["ns"][n] for v in records[2:]])/1e6) for n in ns})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("packs","kernel","crc","out"):p.add_argument(n,type=Path)
    measure(p.parse_args())
