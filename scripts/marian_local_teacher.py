"""Frozen Marian-only parent table. Dense teacher study, not a streamed runtime."""
import argparse
from pathlib import Path
import numpy as np
import torch
from fit_marian_local_parent import stripes
from harpq import mixtral_wsl as wsl
from harpq.down_fallback import fields,geometry,reconstruct
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.marian_local_parent import MODES,unwire
from marian_encoder_stage import checksum
from marian_wmt_teacher import DenseBand,GPU,run
from prepare_marian_bands import save

TABLE='f7215efafb1bdfbce9bf262fd4824c277c1a74bb562148ac9dbdb0dd32020cec'

def worker(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    kind,a.arm=a.variant.split('-');crc=checksum(a.crc)
    if (kind=='local')!=a.table.exists():raise ValueError('unexpected auxiliary file visibility')
    tables=unwire(bound_bytes(a.table,TABLE,4096)) if kind=='local' else None
    def factory(arm,i,oracle,seal,fixed,bias):
        layer=DenseBand(arm,i,oracle,seal,fixed,bias)
        ordinary=[];base=[]
        for p in stripes(a.pack,seal,i,2,crc):
            f=fields(p,512);ordinary.append(reconstruct(*f,geometry(2)[0]))
            if tables is not None:base.append(reconstruct(*f,tables[i]))
        if np.concatenate(ordinary).T.tobytes()!=layer.base.cpu().numpy().tobytes():
            raise ValueError('packet parent differs from archived W4')
        if tables is not None:layer.base.copy_(torch.from_numpy(np.concatenate(base).T.copy()))
        return layer
    run(a,projection=factory)
    save(a.out.with_name('receipt.json'),dict(variant=a.variant,table=TABLE if tables is not None else None,
        result=sha256_file(a.out),idle=idle,scope=Path('/proc/self/cgroup').read_text().strip()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('variant',choices=MODES)
    for k in ('panel','core','cal','oracle','pack','crc','table','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):worker(a)
