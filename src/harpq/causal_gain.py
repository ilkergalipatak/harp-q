"""HQCGAIN1: four signed sixteenth-steps bound to a specific funded FFN policy."""
from hashlib import sha256
import struct
import numpy as np
from .conditional_up import VBANK
from .integrity import crc32c

ARMS=('unit',*(f'{side}{i}' for i in range(4) for side in ('m','p')))


def grid(k):
    if k not in ARMS:raise ValueError('unknown gain probe')
    a=[0]*4
    if k!='unit':a[int(k[1])]=1 if k[0]=='p' else -1
    return a


def choose(loss):
    if set(loss)!=set(ARMS) or any(np.shape(x)!=(32,) or not np.isfinite(x).all() for x in loss.values()):
        raise ValueError('expected nine complete fit arms')
    table={};out=[]
    for i in range(4):
        for s in 'mp':
            k=s+str(i);d=loss[k]-loss['unit']
            table[k]=dict(mean=float(d.mean()),se=float(d.std(ddof=1)/np.sqrt(32)),
                          halves=[float(h.mean()) for h in np.split(d,2)])
        lo,hi=table['m'+str(i)],table['p'+str(i)];best=min((lo,hi),key=lambda x:x['mean'])
        keep=lo['mean']!=hi['mean'] and max(best['halves'])<0 and best['mean']+best['se']<0
        out.append((-1 if best is lo else 1) if keep else 0)
    return out,table


def page(a):
    if len(a)!=4 or any(type(v)!=int or v not in (-1,0,1) for v in a):raise ValueError('unknown gain step')
    raw=struct.pack('<8s32s4B4b',b'HQCGAIN1',bytes.fromhex(VBANK),20,60,11,0,*a)
    return (raw+struct.pack('<I',crc32c(raw))).ljust(4096,b'\0')


def open_page(raw,pin):
    if raw is not None and len(raw)==4096 and sha256(raw).hexdigest()==pin:
        steps=list(struct.unpack_from('<4b',raw,44))
        if set(steps)<={-1,0,1} and page(steps)==raw:return steps
    return [0]*4
