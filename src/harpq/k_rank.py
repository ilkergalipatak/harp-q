"""Small optional rank-one packet for a particular verified K prefix."""
from hashlib import sha256
from struct import Struct
import numpy as np
from .integrity import crc32c

HEAD=Struct('<8sIII32s32s32s')


def canonical(x):
    v=np.asarray(x)
    if v.ndim!=1 or not v.size or not np.isfinite(v).all() or not v.any():
        raise ValueError('invalid direction')
    return -v if v[np.argmax(np.abs(v))]<0 else v


def encode_pair(name,parent,u,v):
    a,b=map(np.asarray,(u,v));p=bytes.fromhex(parent)
    if len(p)!=32 or any(w.ndim!=1 or w.dtype!=np.dtype('<f2') or not w.size or w.size%128 or
                         not np.isfinite(w).all() for w in (a,b)):raise ValueError('bad factors')
    payload=a.tobytes()+b.tobytes()
    h=HEAD.pack(b'HQKR0001',a.size,b.size,crc32c(payload),sha256(name.encode()).digest(),p,sha256(payload).digest())
    return h.ljust(4096,b'\0')+payload+bytes(-len(payload)%4096)


def decode_pair(blob,name,parent,rows,cols):
    if min(rows,cols)<=0 or len(blob)!=4096+4096*((2*(rows+cols)+4095)//4096):raise ValueError('wrong size')
    x=np.frombuffer(blob,'<f2',rows+cols,4096)
    u,v=x[:rows],x[rows:]
    if encode_pair(name,parent,u,v)!=blob:raise ValueError('invalid packet identity or contents')
    return u.copy(),v.copy()


def role_gain(initial,corrected):
    a,b=map(lambda x:np.asarray(x,dtype='f8'),(initial,corrected))
    if a.shape!=(8,64) or b.shape!=a.shape or not np.isfinite([a,b]).all() or np.any(a<=0) or np.any(b<0):
        raise ValueError('invalid matched role energies')
    weights=np.random.default_rng(620300).integers(32,size=(10000,32))
    counts=np.stack([(weights==i).sum(1) for i in range(32)])
    sa=a.reshape(8,32,2).sum(2)@counts;sb=b.reshape(8,32,2).sum(2)@counts
    return dict(median=float(np.median(1-b.sum(1)/a.sum(1))),lower=float(np.quantile(np.median(1-sb/sa,axis=0),.05)))
