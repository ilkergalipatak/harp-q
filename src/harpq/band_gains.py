"""Optional research-side gain page; no change to mandatory B1 ancestry."""
from hashlib import sha256
from struct import Struct
import numpy as np
from .integrity import crc32c
from .learned_bands import WIDTH

HEAD=Struct('<8sII32s32sI')
PAGE=61440
ARMS=('new8','plain7','identity7','up7','down7','both7')


def fit_up(x,y):
    """x and y already include the raw gate and unselected mask."""
    if x.shape!=y.shape or x.ndim!=2:raise ValueError('wrong up observations')
    energy=(x*x).sum(axis=0)
    return (1+(x*(y-x)).sum(axis=0)/(1.1*energy).clip(min=1e-20)).clip(.5,2)


def fit_down(x,w,target):
    """Ridge on delta from unit gain. Six matrix-free PCG steps; NumPy or torch."""
    if x.ndim!=2 or w.ndim!=2 or w.shape[1]!=x.shape[1] or target.shape!=(len(x),len(w)):
        raise ValueError('wrong down observations')
    diagonal=(x*x).sum(axis=0)*(w*w).sum(axis=0)
    pre=(1.1*diagonal).clip(min=1e-20)
    def adjoint(v):return (x*(v@w)).sum(axis=0)
    r=adjoint(target-x@w.T);z=r/pre;p=z;rz=(r*z).sum();delta=0*p
    for _ in range(6):
        h=adjoint((x*p)@w.T)+.1*diagonal*p
        a=rz/(p*h).sum().clip(min=1e-30);delta=delta+a*p;r=r-a*h
        z=r/pre;next_rz=(r*z).sum();p=z+(next_rz/rz.clip(min=1e-30))*p;rz=next_rz
    return (1+delta).clip(.5,2)


def gain_frame(layer,bank,up,down):
    v=np.asarray([up,down])
    if (type(layer)!=int or not 0<=layer<32 or len(bank)!=64 or v.shape!=(2,WIDTH) or
            v.dtype!=np.dtype('<f2') or not np.isfinite(v).all() or np.min(v)<.5 or np.max(v)>2):
        raise ValueError('wrong gain page')
    body=v.tobytes();raw=HEAD.pack(b'HQG70001',layer,WIDTH,bytes.fromhex(bank),sha256(body).digest(),crc32c(body))+body
    return raw+bytes(PAGE-len(raw))


def read_gains(raw,layer,bank):
    if len(raw)!=PAGE:raise ValueError('short gain page')
    v=np.frombuffer(raw,'<f2',count=2*WIDTH,offset=HEAD.size).reshape(2,WIDTH)
    if gain_frame(layer,bank,*v)!=raw:raise ValueError('gain identity or padding')
    return v.copy()
