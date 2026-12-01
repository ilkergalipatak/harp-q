"""O_DIRECT -> one pinned buffer -> one compressed CUDA buffer -> ordinary fused HQRA."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from anchor_device import Fused
from audit_qcompact import GPU, LIB, require
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_native import CompactReader
from harpq.anchor_packets import decode_stripe, length, read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_scale import GATES, expected_opens, physical_requests
from harpq.mistral_packing import native_checksum
from screen_k_attest import CRC

PACK='b75b0894b83bad7d99c876c59ab81631c6af14bf8838bf3d3f15469300c3a85d'


@torch.inference_mode()
def run(pack,hole,library,crc):
    cg=cgroup(4)
    require(sha256_file(library)==LIB and sha256_file(crc)==CRC)
    mats=json.loads(bound_bytes(pack/'manifest.json',PACK,65536))['matrices']
    require(set(mats)==GATES)
    checksum=native_checksum(crc)
    ids=(0,31);partial={f'model.layers.{i}.mlp.gate_proj' for i in ids}
    require({p.name for p in hole.iterdir()}=={f'{n}.{j}' for n in partial for j in (0,2,3)})
    clean=CompactReader(pack,mats,direct=True,checksum=checksum)
    missing=CompactReader(hole,{n:mats[n] for n in partial},direct=True,checksum=checksum)
    recorded=[]; watching=False
    def capture(event,args):
        if watching and event=='open' and isinstance(args[0],str):
            recorded.append((args[0],args[2]))
    sys.addaudithook(capture)
    x=np.random.default_rng(620477).standard_normal((4,4096)).astype('f4')
    x[1:3]=0;x[2,[0,-1]]=[1,-1]
    host_x=x.astype('f8'); entries=[]
    with wsl.gpu_lock(GPU):
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
        h=torch.empty(clean.max_payload,dtype=torch.uint8,pin_memory=True)
        dev=torch.empty_like(h,device='cuda')
        activation=torch.tensor(x[None],device='cuda'); op=Fused(library)
        require(h.is_pinned())
        for i,depth,absent in physical_requests():
            n=f'model.layers.{i}.mlp.gate_proj'; m=mats[n]; rows,cols=m['shape']
            source=hole if absent else pack
            recorded.clear();watching=True
            try:
                used,file_bytes,h2d=(missing if absent else clean).load(n,depth,h.numpy())
            finally: watching=False
            stages=expected_opens(depth,absent)
            require([p for p,_ in recorded]==[str(source/f'{n}.{s}') for s in stages] and
                    all(flags & os.O_DIRECT for _,flags in recorded))
            require(used==(1 if absent else depth) and file_bytes==sum(m['size'][:used]) and
                    h2d==rows//128*sum(length(cols,s) for s in range(used)))
            dev[:h2d].copy_(h[:h2d],non_blocking=True)
            result=op(dev[:h2d],activation,rows,cols,used)[0].cpu().numpy()
            ref=np.empty((4,rows),'f8')
            for row,parts,_ in read_matrix(pack,n,m,used,checksum):
                require(len(parts)==used)
                ref[:,row:row+128]=host_x@decode_stripe(parts,cols).astype('f8').T
            np.testing.assert_allclose(result,ref,rtol=2e-5,atol=3e-5)
            err=result.astype('f8')-ref; nonzero=[0,2,3]
            rel=float(max(np.linalg.norm(err[nonzero],axis=1)/np.linalg.norm(ref[nonzero],axis=1)))
            require(rel<=1e-5 and not result[1].any())
            entries.append(dict(layer=i,request=depth,hole=absent,used=used,stages=stages,file=file_bytes,h2d=h2d,
                       max_abs=float(np.max(np.abs(err))),max_row_rel=rel,output=sha256(result.tobytes()).hexdigest()))
    clean.close();missing.close()
    events=dict(s.split() for s in (cg/'memory.events').read_text().splitlines())
    require(events['oom']==events['oom_kill']=='0')
    return dict(pack=PACK,kernel=LIB,gpu=GPU,idle=idle,scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),
                host_events=events,bytes_w4=[sum(v[k] for v in entries[:32]) for k in ('file','h2d')],
                scalars=len(entries)*4*14336,entries=entries)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pack','hole','library','crc'): p.add_argument(k,type=Path)
    print(json.dumps(run(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
