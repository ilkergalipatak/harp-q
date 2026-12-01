"""Create a separate same-format, all-prefix-guarded Mistral gate overlay on CPU only."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from budget_scope import cgroup
from harpq.anchor_packets import frame,read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_guard import select_groups
from harpq.mistral_gate_history import catalog,FIT
from harpq.mistral_gate_scale import GATES
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from qgroup_study import CRC,MANIFEST,write


def matrix(n,t,original,om,fit,fm,out,crc):
    if om['size']!=fm['size'] or list(t.get_shape())!=om['shape'] or om['shape']!=[14336,4096]:
        raise ValueError('unexpected gate geometry')
    sums=np.zeros((3,4),'f8');selected=rows=0;digests=[sha256() for _ in range(4)]
    readers=[read_matrix(root,n,meta,4,crc) for root,meta in ((original,om),(fit,fm))]
    with ExitStack() as stack:
        files=[stack.enter_context((out/f'{n}.{i}').open('xb')) for i in range(4)]
        for (r,a,_),(r2,b,_) in zip(*readers,strict=True):
            if r!=r2 or r!=rows:raise ValueError('unpaired stripes')
            bits,keep,loss=select_groups(t[r:r+128].float().numpy(),a,b)
            parent=bytes(32)
            for i,body in enumerate(bits):
                v=frame(n,r,4096,i,parent,body,crc);files[i].write(v);digests[i].update(v);parent=sha256(v).digest()
            sums+=loss;selected+=int(keep.sum());rows+=128
        sizes=[f.tell() for f in files]
    if sizes!=om['size'] or rows!=14336:raise ValueError('stage byte bill')
    built=dict(shape=om['shape'],size=sizes,sha=[h.hexdigest() for h in digests])
    if sum(len(p)==4 for _,p,_ in read_matrix(out,n,built,4,crc))!=112:raise ValueError('pack read-back')
    return built,dict(sse=sums.tolist(),selected=selected,groups=rows*4096//128)


def build(model,original,fit,library,out):
    cgroup(4);torch.set_num_threads(1)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha256_file(library)!=CRC:raise ValueError('CPU-only pinned CRC')
    orig=json.loads(bound_bytes(original/'manifest.json',MANIFEST,1<<20))['matrices']
    fitted=catalog(fit/'manifest.json',MANIFEST);crc=native_checksum(library)
    old_stats=json.loads(bound_bytes(fit/'weights.json','b08a7063099a2331b99dc765f68c598984f50975cc57865798d26b1d0224ed43',32768))
    pack=out/'pack';pack.mkdir(mode=0o700);mats={};stats={}
    for file,(size,pin) in SHARDS.items():
        path=model/file
        if path.stat().st_size!=size or sha256_file(path)!=pin:raise ValueError('unexpected BF16 source')
        with safe_open(path,framework='pt',device='cpu') as z:
            for n in sorted(GATES):
                key=n+'.weight'
                if key not in z.keys():continue
                t=z.get_slice(key)
                if n in mats or t.get_dtype()!='BF16':raise ValueError('weight identity')
                mats[n],stats[n]=matrix(n,t,original,orig[n],fit,fitted[n],pack,crc)
                scored=np.array(stats[n]['sse'])
                if (not np.allclose(scored[:2],[old_stats[n][k] for k in ('original_sse','candidate_sse')],rtol=1e-11,atol=0)
                        or np.any(scored[2]>scored[0])):raise ValueError('prefix regression or reference mismatch')
                print('read back gate',len(mats),flush=True)
    if set(mats)!=GATES:raise ValueError('incomplete gate set')
    total=np.sum([v['sse'] for v in stats.values()],axis=0)
    kept=float((total[0,1]-total[2,1])/(total[0,1]-total[1,1]))
    write(pack/'manifest.json',dict(format='HQRA0001-gate-guard-v1',original=MANIFEST,fit=FIT,
                                   shards=SHARDS,matrices=mats))
    write(out/'verified.json',dict(pack=sha256_file(pack/'manifest.json'),matrices=stats,sse=total.tolist(),
          selected=sum(v['selected'] for v in stats.values()),groups=sum(v['groups'] for v in stats.values()),
          retained_w4_gain=kept,advance_development=bool(kept>=.25 and np.all(total[2]<=total[0]))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','original','fit','library','out'):p.add_argument(k,type=Path)
    build(**vars(p.parse_args()))
