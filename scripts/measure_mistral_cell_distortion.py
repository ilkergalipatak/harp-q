"""Exact scan of one registered projection family in the checkpoint and the two packs."""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
from harpq.anchor_packets import read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_distortion import stripe,summary,down_summary
from harpq.mistral_cell_pack import wire_name,projection_scope
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from qgroup_study import CRC,MANIFEST,write


def measure(model,old,new,lib,out,down_admission=None):
    role='down' if down_admission else 'up';expected,shape=projection_scope(role)
    extra={}
    if down_admission:
        dev=json.loads(bound_bytes(down_admission,'ea40796c07756509ad7050829a7edba84661cd1a8668af14fc0ab66efcfd2d06',65536))
        pin=dev['pack']
        if dev['advance'] is not True:raise ValueError('unqualified down pack')
    else:pin='8f26572dcbc19ce460b1bb396b942a9298ef8402ca619f87109ab9e821dc4fa3'
    a=json.loads(bound_bytes(old/'manifest.json',MANIFEST,1<<20))['matrices']
    b=json.loads(bound_bytes(new/'manifest.json',pin,65536))['matrices']
    if sha256_file(lib)!=CRC or set(b)!=expected:raise ValueError('wrong pack or CRC')
    crc=native_checksum(lib);layers=[None]*32;dtypes=set()
    for f,(size,h) in SHARDS.items():
        p=model/f
        if p.stat().st_size!=size or sha256_file(p)!=h:raise ValueError('changed checkpoint')
        with safe_open(p,framework='pt',device='cpu') as s:
            for i in range(32):
                n=f'model.layers.{i}.mlp.{role}_proj'
                if n+'.weight' not in s.keys():continue
                t=s.get_slice(n+'.weight');dtypes.add(t.get_dtype());v=np.zeros((3,9))
                if layers[i] is not None or list(t.get_shape())!=shape:raise ValueError('matrix geometry')
                for (r,orig,_),(j,cand,_) in zip(read_matrix(old,n,a[n],4,crc),
                        read_matrix(new,wire_name(n),b[n],4,crc),strict=True):
                    if r!=j:raise ValueError('stripe order differs')
                    v+=stripe(t[r:r+128].float().numpy(),orig,cand)
                layers[i]=v.tolist();print('scanned',i,flush=True)
    if down_admission:extra=dict(role=role,actual=down_summary(layers,dev['down_depths']))
    write(out,dict(**extra,pack=pin,original=MANIFEST,shards=SHARDS,dtypes=sorted(dtypes),layers=layers,summary=summary(layers)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','old','new','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('--down-admission',type=Path)
    measure(**vars(p.parse_args()))
