"""Optional, prefix-bound reconstruction coefficients; not an additional K residual plane."""
from hashlib import sha256
import struct
import numpy as np
from .integrity import crc32c


def fit_offsets(cross,energy):
    c,e=np.asarray(cross,dtype='f8'),np.asarray(energy,dtype='f8')
    if (c.ndim!=1 or not len(c) or c.shape!=e.shape or not np.isfinite([c,e]).all()
            or (e<0).any() or ((e==0)&(c!=0)).any()):
        raise ValueError('invalid row statistics')
    return np.clip(np.divide(c,e,out=np.zeros_like(c),where=e>0),-2,1).astype('<f2')


def encode_offset(name,parent,values):
    v=np.asarray(values)
    if (v.dtype!=np.dtype('<f2') or v.ndim!=1 or not len(v) or len(v)%128
            or not np.isfinite(v).all() or np.any((v < -2)|(v > 1))):
        raise ValueError('invalid reconstruction offsets')
    digest=bytes.fromhex(parent)
    if len(digest)!=32:raise ValueError('invalid parent SHA')
    body=v.tobytes()
    h=struct.pack('<8sII32s32s32s',b'HQKF0001',len(v),crc32c(body),
                  sha256(name.encode()).digest(),digest,sha256(body).digest())
    return h.ljust(4096,b'\0')+body+bytes(-len(body)%4096)


def decode_offset(blob,name,parent,rows):
    if rows<=0 or rows%128 or len(blob)!=4096+4096*((2*rows+4095)//4096):
        raise ValueError('invalid side packet length')
    v=np.frombuffer(blob,dtype='<f2',count=rows,offset=4096)
    if encode_offset(name,parent,v)!=blob:raise ValueError('bad header, ancestry, padding or payload')
    return v.copy()


def screen_choice(half_full,half_base,learned_full,learned_base,learned_half):
    if not np.isfinite([half_full,half_base,learned_full,learned_base,learned_half]).all():
        raise ValueError('invalid upper bounds')
    half=half_full<=np.log1p(.01) and half_base<0
    learned=learned_full<=np.log1p(.01) and learned_base<0
    if learned and (not half or learned_half<0):return 'learned'
    return 'half' if half else None


def error_budget(residual,cross,energy,beta):
    """Fraction of local output squared error removed on identical real inputs."""
    r,c,e,b=(np.asarray(v,dtype='f8') for v in (residual,cross,energy,beta))
    if (r.ndim!=1 or not r.size or not r.shape==c.shape==e.shape==b.shape or
            not np.isfinite([r,c,e,b]).all() or np.any(r<0) or not r.sum()>0 or
            np.any(e<0) or np.any((e==0)&(c!=0)) or np.any(c*c>r*e*(1+1e-10))):
        raise ValueError('invalid paired energy')
    def gain(v):return float(np.sum(2*v*c-v*v*e)/r.sum())
    return dict(half=gain(-.5),learned=gain(b),oracle=gain(np.divide(c,e,out=np.zeros_like(c),where=e>0)))
