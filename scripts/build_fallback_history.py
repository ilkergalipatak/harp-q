"""Offline MBL1 conversion and independent full readback. Never modifies a source pack."""
import argparse
from pathlib import Path
import numpy as np
from budget_scope import cgroup,save
from harpq.anchor_packets import read_matrix
from harpq.fallback_history import depth,leaf_size
from harpq.integrity import sha256_file
from harpq.mc1_band_file import publish,fetch
from harpq.mistral_cell_pack import wire_name
from qualify_mc1_band_device import PACK,IO,read,checksum

def build(a):
    cgroup(2);idx=read(a.mc1/'manifest.json',PACK)['matrices'];prior=read(a.old,IO)['layers']
    if len(idx)!=32:raise ValueError('expected 32 down tensors')
    crc=checksum(a.crc);rows={}
    for i in range(32):
        n=f'model.layers.{i}.mlp.down_proj';m=idx[n];d=depth(n)+1
        spec=(n,4096,14336,d,m['sha'][:d]);codes=np.empty((4096,3584),'u1');count=0
        for row,parts,_ in read_matrix(a.mc1,wire_name(n),m,d,crc):
            if row!=128*count or len(parts)!=d:raise ValueError('source chain incomplete')
            codes[row:row+128]=np.frombuffer(parts[-1],'u1').reshape(128,-1);count+=1
        if count!=32:raise ValueError('missing rows')
        dest=a.out/(n+'.mbl1');header=publish(dest,spec,codes,crc);h=sha256_file(dest)
        if i<2 and (h,header)!=(prior[n]['file'],prior[n]['header']):raise ValueError('original fixture changed')
        for j in range(0,224,32):
            got,_=fetch(dest,spec,header,list(range(j,j+32)),direct=True,checksum=crc)
            for b in range(j,j+32):
                if got[b]!=codes[:,16*b:16*b+16].tobytes():raise ValueError('physical layout mismatch')
        rows[n]=dict(sha=h,header=header,bytes=leaf_size(dest),depth=d)
        if (i+1)%8==0:print('verified',i+1,'sidecars',flush=True)
    save(a.out/'catalog.json',dict(format='MBL1',pack=PACK,prior=IO,matrices=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('mc1','old','crc','out'):p.add_argument(k,type=Path)
    build(p.parse_args())
