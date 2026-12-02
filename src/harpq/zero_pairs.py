"""HQZERO01 private paired-plane experiment. Does not alter the release decoder."""
from hashlib import sha256

import numpy as np

from .integrity import crc32c
from .pair_stripe import ENTRY, planes, rebuild

COST=(0,1,1,2)


def allocate(errors,budget):
    """Minimize calibration error at an exact plane count; last-group tie goes to lowest mask."""
    x=np.asarray(errors,dtype='f8')
    if (x.ndim!=2 or x.shape[0]!=4 or x.shape[1]<1 or not np.isfinite(x).all()
            or x.min()<0 or type(budget)!=int or not 0<=budget<=2*x.shape[1]):
        raise ValueError('invalid fit or plane count')
    cost=np.full(budget+1,np.inf);cost[0]=0
    back=np.zeros((x.shape[1],budget+1),'u1')
    for j in range(x.shape[1]):
        candidates=np.full((4,budget+1),np.inf)
        for k,used in enumerate(COST):
            if used<=budget:
                candidates[k,used:]=cost[:budget+1-used]+x[k,j]
        back[j]=candidates.argmin(axis=0)
        cost=candidates.min(axis=0)
    if not np.isfinite(cost[budget]):
        raise ValueError('no finite allocation')
    out=np.empty(x.shape[1],'u1')
    for j in range(len(out)-1,-1,-1):
        k=int(back[j,budget]);out[j]=k;budget-=COST[k]
    return out


def bill(mask,n):
    if type(mask)!=int or mask not in range(4) or type(n)!=int or n<=0:
        raise ValueError('invalid geometry')
    h=COST[mask]
    return ((168-4*h)*n,64*h*n)


def encode(mask,gate,up,*,crc=crc32c):
    n=len(gate);bill(mask,n);mandatory=[];optional=[]
    for bit,a in zip((1,2),(gate,up),strict=True):
        a=np.asarray(a)
        if a.dtype!=np.uint8 or a.shape!=(n,144 if mask&bit else 84):
            raise ValueError('invalid projection layout')
        if mask&bit:
            hi,lo=planes(a);mandatory.append(hi);optional.append(lo)
        else:
            mandatory.append(a.tobytes())
    p=b''.join(mandatory);c=b''.join(optional);h=sha256(p).digest()
    return ENTRY.pack(mask,crc(p),crc(c),h,sha256(c).digest(),h),p,c


def decode(record,parent,child,n,*,crc=crc32c):
    """The caller must authenticate the index. None requests the mandatory prefix."""
    if len(record)!=ENTRY.size or record[1:4]!=bytes(3):raise ValueError('invalid index record')
    mask,pc,cc,ph,ch,anc=ENTRY.unpack(record)
    pb,cb=bill(mask,n)
    if len(parent)!=pb or sha256(parent).digest()!=ph or ph!=anc or crc(parent)!=pc:
        raise ValueError('invalid mandatory packet')
    if cb==0 and (cc!=crc(b'') or ch!=sha256(b'').digest()):
        raise ValueError('invalid empty residual declaration')
    if child is not None and (len(child)!=cb or sha256(child).digest()!=ch or crc(child)!=cc):
        raise ValueError('invalid optional packet')
    pos=off=0;result=[]
    for bit in (1,2):
        high=bool(mask&bit);size=(80 if high else 84)*n;p=memoryview(parent)[pos:pos+size];pos+=size
        if high:
            result.append(rebuild(p,None if child is None else memoryview(child)[off:off+64*n]))
            off+=64*n
        else:
            result.append(np.frombuffer(p,'u1').reshape(n,84))
    return tuple(result)
