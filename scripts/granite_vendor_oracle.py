"""Model-free GPU-0 attention BMM witness; reference output never enters the worker."""
import argparse
import itertools
import json
import os
from pathlib import Path
import numpy as np
from harpq.granite_vendor_witness import LATE_SEEDS, cases, compare


def generate(folder, *, late64=False, seed=None):
    import torch
    from audit_granite_control import GPU
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU or torch.cuda.device_count() != 1:
        raise ValueError("requires GPU 0 only")
    torch.use_deterministic_algorithms(True)
    if seed is not None and (not late64 or seed not in LATE_SEEDS):
        raise ValueError("seed override only supported for the declared late panels")
    rng = np.random.default_rng((seed or LATE_SEEDS[0]) if late64 else 620426)
    perms = list(itertools.permutations((2.**22, -2.**22, .03125)))
    def gpu(x):
        return torch.from_numpy(np.ascontiguousarray(x)).to('cuda', torch.bfloat16)
    def terms(shape):
        return (rng.integers(-7, 8, shape) * np.exp2(rng.integers(-12, 23, shape).astype('f4'))).astype('f4')
    def emit(f, t):
        f.write(t.contiguous().view(torch.uint16).cpu().numpy().astype('<u2', copy=False).tobytes())
    with (folder/'operands').open('xb') as src, (folder/'reference').open('xb') as ref:
        for n, rep in cases(late64=late64):
            k, v = terms((8,n,64)), terms((8,64,n))
            if rep % 2:
                for x in (k,v):
                    half = x.shape[-1]//2
                    x[...,half:2*half] = -x[...,:half]
                    x[:] = rng.permuted(x,axis=-1)
            q, g = np.ones((16,1,64),'f4'), np.ones((16,1,n),'f4')
            if 4 <= rep < 8:
                q = rng.normal(size=q.shape).astype('f4')
                g = rng.normal(size=g.shape).astype('f4')
            if rep >= 8:
                v.fill(0)
                v[:,:,:3] = perms[rep-8]
            q,g = gpu(q)[None],gpu(g)[None]
            if 4 <= rep < 8:
                g = g.float().softmax(-1).bfloat16()
            k,v = gpu(k.repeat(2,axis=0))[None],gpu(v.transpose(0,2,1).repeat(2,axis=0))[None]
            qk,av = q@k.transpose(-2,-1),g@v
            if rep >= 8 and (not (av==av.flatten()[0]).all() or
                             (n==24 and torch.count_nonzero(av).item())):
                raise ValueError("same-coordinate control changed")
            src.write(bytes([n]))
            for t in (q,k,g,v): emit(src,t)
            for t in (qk,av): emit(ref,t)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('--compare',type=Path)
    p.add_argument('--late64',action='store_true',help='independent 32..64 length diagnostic panel')
    p.add_argument('--seed',type=int,choices=LATE_SEEDS)
    a=p.parse_args()
    if a.compare:
        with (a.folder/'reference').open('rb') as ref, a.compare.open('rb') as got:
            rows=compare(ref,got,cases(late64=a.late64))
        bad=[r for r in rows if r['qk'] or r['av']]
        print(json.dumps(dict(products=2*len(rows),outputs=sum(16*(n+64) for n,_ in cases(late64=a.late64)),
                              differences=bad),sort_keys=True))
        raise SystemExit(bool(bad))
    generate(a.folder,late64=a.late64,seed=a.seed)
