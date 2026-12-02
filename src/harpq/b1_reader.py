"""Verified B1 prefixes and fixed-budget placement; never opens a child after a hole."""
from hashlib import sha256
from fractions import Fraction
import os
import mmap
import stat
import numpy as np
from .anchor_packets import HDR
from .w2_first import TAGS,length,size,unwrap

def cost(meta,mode,depth):
    if mode not in TAGS or type(depth)!=int or depth<1:raise ValueError('invalid B1 mode or depth')
    r,c=meta['shape'];tags=TAGS[mode][:depth]
    if r<=0 or r%128 or len(tags)!=depth or not tags or any(meta['sizes'][k] != r//128*size(c,k) for k in tags):
        raise ValueError('wrong B1 geometry')
    return sum(meta['sizes'][k] for k in tags),r//128*sum(length(c,k) for k in tags)

def placement(costs,gpu,ram):
    if any(type(v)!=int or v<0 for v in (gpu,ram)) or any(
            len(z)!=2 or any(type(v)!=int or v<=0 for v in z) or z[0]<z[1] for z in costs.values()):
        raise ValueError('invalid B1 placement budget or costs')
    slots={};order=sorted(costs,key=lambda n:(-Fraction(*costs[n]),n))
    for tier,lim in [('gpu',gpu),('ram',ram)]:
        used=0
        for n in order:
            count=costs[n][1]
            if n not in slots and count<=lim-used:
                slots[n]=(tier,used,count);used+=count
    return slots

class Reader:
    def __init__(self,root,meta,mode,crc,*,direct=True):
        self.root=root;self.meta=meta;self.mode=mode;self.crc=crc;self.direct=direct;self.admitted={}
        if not meta or any(not n or not n.isascii() or not all(p.isalnum() or p in '._' for p in n) or n in ('.','..') for n in meta):raise ValueError('invalid name')
        if direct and not hasattr(os,'O_DIRECT'):raise RuntimeError('O_DIRECT unavailable on this platform')
        self.max_payload=max(cost(m,mode,m.get('limit',len(TAGS[mode])))[1] for m in meta.values())
        self.raw=mmap.mmap(-1,max(m['sizes'][k] for m in meta.values() for k in TAGS[mode][:m.get('limit')]))
    def close(self):self.raw.close()
    def load(self,n,depth,out,*,before_write=None):
        if type(depth)!=int or depth not in range(1,len(TAGS[self.mode])+1):raise ValueError('invalid prefix depth')
        m=self.meta[n];r,c=m['shape'];depth=min(depth,m.get('limit',depth));_,required=cost(m,self.mode,depth)
        if (out.dtype!=np.uint8 or out.ndim!=1 or len(out)<required or not out.flags.c_contiguous or not out.flags.writeable):
            raise ValueError('invalid compact destination')
        parents=None;used=total=off=0
        for tag in TAGS[self.mode][:depth]:
            try:fd=os.open(self.root/(n+'.'+tag),os.O_RDONLY|os.O_NOFOLLOW|(os.O_DIRECT if self.direct else 0))
            except FileNotFoundError:
                if not used:raise
                break
            F=size(c,tag);B=length(c,tag);amount=r//128*F;end=off+r//128*B
            with os.fdopen(fd,'rb',buffering=0) as f,memoryview(self.raw)[:amount] as view:
                st=os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size!=amount or f.readinto(view)!=amount or sha256(view).hexdigest()!=m['sha'][tag]:
                    raise ValueError('wrong B1 stage file')
                if (n,tag) not in self.admitted:
                    hashes=[]
                    for j in range(r//128):
                        blob=bytes(view[j*F:(j+1)*F])
                        unwrap(blob,n,128*j,c,tag,bytes(32) if parents is None else parents[j],self.crc)
                        hashes.append(sha256(blob).digest())
                    self.admitted[n,tag]=hashes
                parents=self.admitted[n,tag]
                if not used and before_write:before_write()
                out[off:end].reshape(-1,B)[:]=np.ndarray((r//128,B),'u1',buffer=view,offset=HDR.size,strides=(F,1))
            off=end;total+=amount;used+=1
        return used,total,off
