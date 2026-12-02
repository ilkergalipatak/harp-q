"""Private two-prefix gate/up study; not a release pack or a four-stage decoder."""
from hashlib import sha256
from struct import Struct

import numpy as np

from .integrity import crc32c

ENTRY = Struct('<B3xII32s32s32s')


def _errors(grid):
    x=np.asarray(grid)
    if x.shape!=(32,2,112) or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('expected two nonnegative error sums per paired stripe')
    return x


def choose(train):
    x=_errors(train)
    return x[:,1]<x[:,0]  # True means gate low / up high. Ties leave up low.


def hold(held,mask):
    x=_errors(held);m=np.asarray(mask)
    if m.dtype!=bool or m.shape!=(32,112):
        raise ValueError('invalid frozen choices')
    def total(b):
        return float(np.where(b,x[:,1],x[:,0]).sum(dtype='f8'))
    return dict(selected=total(m),up_low=total(False),gate_low=total(True),
                rolled=total(np.roll(m,56,axis=1)))


def body_sizes(n):
    if type(n)!=int or n<=0:
        raise ValueError('invalid block count')
    return n*164,n*64


def planes(q4):
    """Q4_K scale/min bytes stay entirely in the mandatory parent."""
    a=np.asarray(q4)
    if a.dtype!=np.uint8 or a.ndim!=2 or a.shape[1]!=144 or len(a)==0:
        raise ValueError('invalid Q4_K blocks')
    v=a[:,16:]
    def pack(z):return (z[:,::2]|(z[:,1::2]<<2)).tobytes()
    return a[:,:16].tobytes()+pack((v>>2)&0x33),pack(v&0x33)


def rebuild(high,low=None):
    if not high or len(high)%80:
        raise ValueError('invalid high plane length')
    n=len(high)//80
    def unpack(raw):
        v=np.frombuffer(raw,'u1').reshape(n,64);out=np.empty((n,128),'u1')
        out[:,::2]=v&0x33;out[:,1::2]=(v>>2)&0x33
        return out
    if low is not None and len(low)!=n*64:
        raise ValueError('invalid residual length')
    meta=np.frombuffer(high,'u1',count=16*n).reshape(n,16)
    wire=(unpack(memoryview(high)[16*n:])<<2)|(0x11 if low is None else unpack(low))
    return np.column_stack((meta,wire))


def entry(gate_low,parent,child,*,crc=crc32c):
    if type(gate_low)!=bool or not parent or len(parent)%164 or len(child)!=len(parent)//164*64:
        raise ValueError('inconsistent paired bodies')
    h=sha256(parent).digest()
    return ENTRY.pack(gate_low,crc(parent),crc(child),h,sha256(child).digest(),h)


def open_pair(record,parent,child=None,*,crc=crc32c):
    """Caller must bind the index digest and record coordinate before use."""
    if len(record)!=ENTRY.size or not parent or len(parent)%164:
        raise ValueError('invalid record or parent length')
    flag,pc,cc,ph,ch,ancestor=ENTRY.unpack(record)
    if flag>1 or record[1:4]!=bytes(3) or sha256(parent).digest()!=ph or ph!=ancestor or crc(parent)!=pc:
        raise ValueError('invalid pair parent')
    n=len(parent)//164
    if child is not None and (len(child)!=n*64 or sha256(child).digest()!=ch or crc(child)!=cc):
        raise ValueError('invalid pair residual')
    return bool(flag),rebuild(memoryview(parent)[84*n:],child),parent[:84*n]
