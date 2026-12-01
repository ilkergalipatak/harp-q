"""Offline weights-only converter for the MC1 leaf-selection sidecar."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch
from safetensors import safe_open
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import read_matrix
from harpq.down_generation import PACK,DOWNS
from harpq.down_leaf_gain import gains
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_device import expand
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cells import decode
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from qgroup_study import CRC,GPU,MANIFEST,write


def checkpoint(model,verify):
    owners={}
    for f,(size,pin) in SHARDS.items():
        p=model/f
        if verify and (p.stat().st_size!=size or sha256_file(p)!=pin):raise ValueError('wrong checkpoint')
        with safe_open(p,framework='pt',device='cpu') as shard:
            for n in DOWNS:
                if n+'.weight' in shard.keys():
                    if n in owners:raise ValueError('duplicate down weight')
                    owners[n]=p
    if set(owners)!=DOWNS:raise ValueError('missing down weights')
    return owners


@torch.inference_mode()
def build(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    owners=checkpoint(a.model,True)
    m=json.loads(bound_bytes(a.mc1/'manifest.json',PACK,1<<20))
    if (m['original']!=MANIFEST or set(m['matrices'])!=DOWNS or sha256_file(a.crc)!=CRC):
        raise ValueError('not MC1')
    crc=native_checksum(a.crc);table=np.empty((32,14336),'<f4');records=[]
    offsets=np.arange(0,14336,131)
    shifts=torch.tensor([0,2,4,6],device='cuda',dtype=torch.uint8)
    for i in range(32):
        n=f'model.layers.{i}.mlp.down_proj';d=4 if i in (1,24,29,30) else 3
        mtx=m['matrices'][n];c=torch.zeros(14336,device='cuda',dtype=torch.float64)
        witness=np.zeros(len(offsets),'f8');stage_bytes=0
        with safe_open(owners[n],framework='pt',device='cpu') as shard:
            t=shard.get_slice(n+'.weight')
            if t.get_dtype()!='BF16' or t.get_shape()!=[4096,14336]:raise ValueError('wrong type/shape')
            for row,parts,cost in read_matrix(a.mc1,wire_name(n),mtx,d,crc):
                if len(parts)!=d:raise ValueError('incomplete refinement')
                orig=t[row:row+128].float();ref=orig.to(device='cuda',dtype=torch.float64)
                lo=expand(parts[:-1],14336,shifts).double();hi=expand(parts,14336,shifts).double()
                c+=((ref-lo).square()-(ref-hi).square()).sum(0);stage_bytes+=cost
                # Decode independently on CPU and verify every output row for the sampled columns.
                left=decode(parts[:-1],14336)[:,offsets];right=decode(parts,14336)[:,offsets]
                witness+=gains(orig.numpy()[:,offsets],left,right)
        table[i]=c.cpu().numpy()
        np.testing.assert_allclose(table[i,offsets],witness,rtol=1e-6,atol=1e-12)
        if not np.isfinite(table[i]).all() or stage_bytes!=sum(mtx['size'][:d]):raise ValueError('bad conversion')
        records.append(dict(depth=d,source=mtx['sha'][:d],bytes=stage_bytes,
                            hash=sha256(table[i].tobytes()).hexdigest()))
        if (i+1)%8==0:print('sealed',i+1,'layers',flush=True)
    raw=table.tobytes()
    with (a.out/'gain.f32').open('xb') as f:f.write(raw)
    write(a.out/'manifest.json',dict(sha=sha256(raw).hexdigest(),bytes=len(raw),mc1=PACK,
        sources=SHARDS,layers=records,gpu=GPU,idle=idle,scope=cg.name))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','mc1','crc','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):build(a)
