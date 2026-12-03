"""Private two-plane experiment for one authenticated Mistral Q4_K extent."""
from hashlib import sha256
from struct import Struct

import numpy as np

from .q4_endpoint_split import _base, midpoint, paid_values, restore, split


SOURCE='9e995abf8add044eca5979dbdb9cc6896cec4365c0bede4ec80e978618eacec9'
HEADER=Struct('<8sBBII32s32s32s')
U32=Struct('<I')
ZERO=bytes(32)


def _frame(k,s,n,body,parent):
    head=HEADER.pack(b'HQANCH01',k,s,n,len(body),bytes.fromhex(SOURCE),parent,sha256(body).digest())
    return head+body+bytes((-(len(head)+len(body)))%4096)


def encode(blocks,k):
    if (type(k)!=int or not 0<=k<64 or blocks.dtype!=np.uint8 or blocks.ndim!=2 or
            blocks.shape[1]!=144 or not 1<=len(blocks)<=3840):
        raise ValueError('invalid down-projection chunk')
    base=[];children=[]
    for i in range(0,len(blocks),2048):
        b,c=split(blocks[i:i+2048])
        base.extend((U32.pack(len(b)),b));children.append(c)
    p=_frame(k,0,len(blocks),b''.join(base),ZERO)
    return p,_frame(k,1,len(blocks),b''.join(children),sha256(p).digest())


def _parse(frame,k,s,parent):
    if not isinstance(frame,bytes) or not frame or len(frame)%4096 or len(frame)>512*1024:
        raise ValueError('invalid aligned frame')
    magic,idx,stage,n,length,source,dep,h=HEADER.unpack_from(frame)
    start=HEADER.size;end=start+length
    if ((magic,idx,stage,source,dep)!=(b'HQANCH01',k,s,bytes.fromhex(SOURCE),parent)
            or not 1<=n<=3840 or ((end+4095)//4096)*4096!=len(frame) or any(frame[end:])):
        raise ValueError('invalid frame identity, dependency or padding')
    body=frame[start:end]
    if sha256(body).digest()!=h:raise ValueError('frame payload checksum')
    return n,body


def _slices(p,c,k):
    n,base=_parse(p,k,0,ZERO)
    low=None
    if c is not None:
        count,low=_parse(c,k,1,sha256(p).digest())
        if count!=n or len(low)!=64*n:raise ValueError('wrong child geometry')
    off=0
    for i in range(0,n,2048):
        size=min(2048,n-i)
        if off+4>len(base):raise ValueError('short base table')
        length,=U32.unpack_from(base,off);off+=4
        if off+length>len(base):raise ValueError('short base slice')
        b=base[off:off+length];off+=length
        yield b,None if low is None else low[i*64:(i+size)*64],size
    if off!=len(base):raise ValueError('trailing base bytes')


def decode(p,c,k,*,raw=False):
    if c is None and raw:raise ValueError('full raw endpoint requires low plane')
    out=[]
    for b,low,size in _slices(p,c,k):
        if low is None:value=midpoint(b,size)
        else:
            v=restore(b,low,size)
            value=v if raw else paid_values(v)
        out.append(value)
    return np.concatenate(out)


def gpu_blocks(p,c,k):
    """Original packed blocks, or authenticated MSBs with zero low bits for GPU midpoint decode."""
    if c is not None:return decode(p,c,k,raw=True)
    out=[]
    for b,_,n in _slices(p,None,k):
        meta,high=_base(b,n)
        out.append(np.column_stack((meta,high)))
    return np.concatenate(out)
