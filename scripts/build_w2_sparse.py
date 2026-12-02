"""Offline magnitude-only diagnostic; no text, GPU or original weights in output evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
import torch
from audit_w2_first import BANK
from budget_scope import cgroup
from harpq.ffn_floor import NAMES
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS
from harpq.w2_first import source_names
from harpq.w2_sparse import largest,page

def run(a):
    cg=cgroup(4);roster={};torch.set_num_threads(1)
    for file,(sz,h) in SHARDS.items():
        path=a.model/file
        if path.stat().st_size!=sz or sha256_file(path)!=h:raise ValueError('wrong original shard')
        with safe_open(path,framework='pt',device='cpu') as src:
            for n,key in source_names(src.keys()):
                raw=src.get_slice(key);r,c=raw.get_shape()
                if raw.get_dtype()!='BF16' or sorted((r,c))!=[4096,14336] or n in roster:raise ValueError('wrong matrix')
                seed=520066+NAMES.index(n);random=np.sort(np.random.default_rng(seed).choice(r*c,256,replace=False)).astype('<u4')
                rv=np.empty(256,'<u2');pos=mag=None;tv=None
                for row in range(0,r,128):
                    v=raw[row:row+128].view(torch.uint16).numpy().reshape(-1);off=row*c
                    mask=(random>=off)&(random<off+v.size);rv[mask]=v[random[mask]-off]
                    top,mx=largest(v,off,256,pos,mag);now=top>=off;new=np.empty(256,'<u2');new[now]=v[top[now]-off]
                    if pos is not None:
                        order=np.argsort(pos);new[~now]=tv[order[np.searchsorted(pos[order],top[~now])]]
                    pos,mag,tv=top,mx,new
                order=np.argsort(pos);entries={}
                for lane,idx,val in (('top',pos[order],tv[order]),('random',random,rv)):
                    blob=page(n,BANK,r*c,lane,idx,val)
                    with (a.out/(n+'.'+lane)).open('xb') as f:f.write(blob)
                    entries[lane]=sha256(blob).hexdigest()
                roster[n]=entries
    if set(roster)!=set(NAMES):raise ValueError('wrong coverage')
    for fname,v in [('manifest.json',dict(format='HQSX0001',bank=BANK,matrices=roster,seed=520066)),
                    ('scope.json',dict(scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))]:
        with (a.out/fname).open('x') as f:json.dump(v,f,sort_keys=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','out'):p.add_argument(n,type=Path)
    run(p.parse_args())
