"""Fit on even gate layers, seal 320 bytes, then score odd gates without updating the table."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from budget_scope import cgroup
from harpq.anchor_packets import decode_stripe,read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import catalog,FIT
from harpq.mistral_gate_tail_table import add,fit_table,histogram,reconstruct,tails
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from qgroup_study import CRC,MANIFEST,write


def study(model,pack,lib,out):
    cgroup(4);torch.set_num_threads(1)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha256_file(lib)!=CRC:raise ValueError('CPU-only pinned library')
    mats=catalog(pack/'manifest.json',MANIFEST);crc=native_checksum(lib)
    stats=json.loads(bound_bytes(pack/'weights.json','b08a7063099a2331b99dc765f68c598984f50975cc57865798d26b1d0224ed43',32768))
    for k,(size,pin) in SHARDS.items():
        p=model/k
        if p.stat().st_size!=size or sha256_file(p)!=pin:raise ValueError('BF16 shard identity')
    def traverse(parity,depth):
        for k in SHARDS:
            with safe_open(model/k,framework='pt',device='cpu') as z:
                for i in range(parity,32,2):
                    n=f'model.layers.{i}.mlp.gate_proj';key=n+'.weight'
                    if key not in z.keys():continue
                    t=z.get_slice(key);meta=mats[n]
                    if t.get_dtype()!='BF16' or list(t.get_shape())!=meta['shape'] or meta['shape']!=[14336,4096]:
                        raise ValueError('geometry')
                    for r,b,_ in read_matrix(pack,n,meta,depth,crc):
                        if len(b)!=depth:raise ValueError('missing input prefix')
                        yield i,r,b,t[r:r+128].float().numpy()
                    print('finished',('fit','evaluation')[parity],'layer',i,flush=True)
    h=histogram();trained={}
    for i,r,b,w in traverse(0,2):add(h,w,b);trained[i]=trained.get(i,0)+w.size
    expected=14336*4096
    if trained!={i:expected for i in range(0,32,2)}:raise ValueError('wrong fit inventory')
    path=out/'table.f16'
    with path.open('xb') as f:f.write(fit_table(h).tobytes())
    pin=sha256_file(path);t=np.frombuffer(bound_bytes(path,pin,320),'<f2').reshape(8,20)
    write(out/'train.json',dict(table=pin,pack=FIT,weights=trained))
    print('sealed table',pin,flush=True)
    results={};counts={}
    for i,r,b,w in traverse(1,4):
        if i not in results:results[i]=np.zeros((2,2),'f8');counts[i]=0
        parent,child=tails(w,b,t);new=(*b[:2],parent,child)
        if [len(x) for x in new]!=[len(x) for x in b]:raise ValueError('payload size')
        for j,d in enumerate((3,4)):
            for a,y in enumerate((decode_stripe(b[:d],4096),reconstruct(new[:d],4096,t))):
                diff=np.subtract(w,y,dtype='f8')
                results[i][a,j]+=np.square(diff).sum()
        counts[i]+=w.size
    if counts!={i:expected for i in range(1,32,2)} or sha256_file(path)!=pin:raise ValueError('incomplete evaluation')
    rows={};wins=0
    for i,v in results.items():
        old=stats[f'model.layers.{i}.mlp.gate_proj']
        if not np.allclose(v[0],old['candidate_sse'][2:],rtol=1e-11,atol=0):raise ValueError('stored fit mismatch')
        original=np.asarray(old['original_sse'][2:]);wins+=int(np.all(v[1]<=original))
        rows[i]=dict(original=original.tolist(),fit=v[0].tolist(),table=v[1].tolist())
    totals={k:np.sum([row[k] for row in rows.values()],axis=0).tolist() for k in ('original','fit','table')}
    write(out/'verified.json',dict(heldout=counts,pack=FIT,table=pin,table_bytes=320,rows=rows,totals=totals,
          both_no_worse_layers=wins,advance=bool(wins>=12 and np.all(np.array(totals['table'])<totals['original']))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','pack','lib','out'):p.add_argument(k,type=Path)
    study(**vars(p.parse_args()))
