"""HQCOR001: optional ridge-predicted correction to a complete funded V4 FFN."""
import struct
import numpy as np
from .integrity import crc32c
from .lazy_experts import bound_bytes

HEAD=struct.Struct('<8sH32sI')
SIZE=135168
SHAPE=(4096,8)


def frame(layer,parent,b,v):
    if type(layer)!=int or not 0<=layer<32 or len(bytes.fromhex(parent))!=32:
        raise ValueError('invalid correction identity')
    if any(a.shape!=SHAPE or a.dtype!=np.dtype('<f2') or not np.isfinite(a).all() for a in (b,v)):
        raise ValueError('invalid encoded factors')
    raw=b.tobytes()+v.tobytes()
    hdr=HEAD.pack(b'HQCOR001',layer,bytes.fromhex(parent),crc32c(raw))
    return hdr.ljust(4096,b'\0')+raw


def decode(raw,layer,parent):
    if len(raw)!=SIZE or any(raw[HEAD.size:4096]):raise ValueError('correction size/padding')
    magic,idx,pin,c=HEAD.unpack_from(raw);body=memoryview(raw)[4096:]
    if (magic,idx,pin.hex())!=(b'HQCOR001',layer,parent) or c!=crc32c(body):raise ValueError('correction identity/CRC')
    a=np.frombuffer(body,'<f2').reshape(2,*SHAPE)
    if not np.isfinite(a).all():raise ValueError('non-finite factors')
    return a[0],a[1]


def optional(path,layer,parent,digest,*,complete=True):
    if not complete:return None
    try:return decode(bound_bytes(path,digest,SIZE),layer,parent)
    except (OSError,ValueError):return None


def fit_factors(x,y,rank):
    import torch
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not 0<rank<=min(y.shape):raise ValueError('bad calibration geometry')
    x=x.double();y=y.double();k=x@x.T;lam=k.diagonal().mean().item()
    vals,u=torch.linalg.eigh(y@y.T);e=vals[-rank:].flip([0])
    if not lam>0 or not torch.all(e>0):raise ValueError('empty/rank-deficient fit')
    v=(y.T@u[:,-rank:].flip([1]))/e.sqrt()
    s=v[v.abs().argmax(0),torch.arange(rank,device=x.device)].sign();v=v*s
    k.diagonal().add_(lam)
    b=x.T@torch.linalg.solve(k,y@v)
    pred=(x@b.half().double())@v.half().double().T;total=y.square().sum()
    return b,v,dict(ridge=lam,fit_ratio=float((y-pred).square().sum()/total),
                    captured=float(e.sum()/total),orth_error=float((v.T@v-torch.eye(rank,device=x.device)).abs().max()))
