"""Logical purchases in a fixed four-leaf physical V4 group: up, down1, down2, down3."""
import numpy as np
from hashlib import sha256
from .channel_bands import LEAF
from .v4_prefix import BOOK,open_frame
from .integrity import crc32c

QUOTAS=dict(stock=(30,30,30,2),up60=(60,24,8,0),down60=(20,60,12,0),
            shallow=(46,46,0,0),up72=(72,20,0,0),down72=(12,72,8,0))
CONTROL='stock-energy'
INPUT_C='610aabb017431d709995adcb07c45047cce68b0dbb62f7e903e8da8e842f7173'
SEAL_C='00a7d613a22b0928d82a085ccad6baf97554080c8707c3a4a2fdb530b70caa25'
DIAG={'neither':(0,0,0,0),'onlyup':(30,0,0,0),'onlydown':(0,30,30,2)}
ARMS={**{name:(q,False) for name,q in DIAG.items()},
      **{n+'-'+mode:(q,mode=='twopass') for n,q in QUOTAS.items() for mode in ('energy','twopass')}}


def replay_rank(actual,expected,paid):
    """Require the entire ordered paid prefix and a complete permutation; count tail differences."""
    a,b=map(list,(actual,expected));n=len(b)
    if not 0<=paid<=n or sorted(a)!=list(range(n)) or sorted(b)!=list(range(n)) or a[:paid]!=b[:paid]:
        raise ValueError('incomplete rank or different ordered paid prefix')
    return sum(x!=y for x,y in zip(a[paid:],b[paid:],strict=True))


def select_masks(up,down,q):
    if len(q)!=4 or any(type(i)!=int or i<0 or i>112 for i in q) or not q[1]>=q[2]>=q[3]:
        raise ValueError('invalid per-role prefix counts')
    def rank(x):
        x=np.asarray(x,'f8')
        if x.shape!=(112,) or not np.isfinite(x).all():raise ValueError('invalid rank scores')
        return np.argsort(-x,kind='stable')
    u=np.zeros(112,bool);d=np.zeros(112,'u1');u[rank(up)[:q[0]]]=True;r=rank(down)
    for k in q[1:]:d[r[:k]]+=1
    return u,d


def spans(up,down):
    a,d=np.asarray(up),np.asarray(down)
    if a.shape!=(112,) or a.dtype!=bool or d.shape!=(112,) or d.dtype.kind not in 'iu' or (d<0).any() or (d>3).any():
        raise ValueError('invalid physical masks')
    return ([(int(4*k)*LEAF,LEAF) for k in np.flatnonzero(a)]+
            [(int(4*k+1)*LEAF,int(d[k])*LEAF) for k in np.flatnonzero(d)])


def choose(ctrl,candidates):
    ctrl=np.asarray(ctrl,'f8');passing=[]
    if ctrl.shape!=(64,) or not np.isfinite(ctrl).all():raise ValueError('bad baseline')
    for k,x in candidates.items():
        delta=np.asarray(x)-ctrl
        if np.shape(x)!=(64,) or not np.isfinite(delta).all():raise ValueError('bad fit')
        if max(delta[:32].mean(),delta[32:].mean())<0 and np.expm1(delta.mean())<=-.005:
            passing.append((float(delta.mean()),k))
    return min(passing)[1] if passing else None


def open_role(blob,pins,name,k,role,h,parent,crc=crc32c):
    """Validate a purchased up leaf OR a contiguous down chain, never consume a sibling."""
    if (type(k)!=int or not 0<=k<112 or type(h)!=int or role not in ('up','down')
            or (h!=1 if role=='up' else not 1<=h<=3)):raise ValueError('invalid role purchase')
    if len(blob)!=h*LEAF or (role=='down' and parent.hex()!=pins[0]):return None
    terms=[];book=bytes.fromhex(BOOK);root=parent
    for j in range(h):
        raw=blob[j*LEAF:(j+1)*LEAF];pin=sha256(raw).digest()
        if pin.hex()!=pins[(2 if role=='up' else 3)+j]:return None
        try:part=open_frame(raw,name,128*k if role=='up' else 0,0 if role=='up' else k,j+1,book,root,34*4096,crc)
        except ValueError:return None
        terms.append(part);root=pin
    return terms
