"""Private lossless Q4_K coarse frame; no low planes needed to expand its high bits."""
from struct import Struct
import zlib

import numpy as np
from .q4_endpoint_split import _fields

SIZE=Struct('<I')


def parent_context(meta):
    n=len(meta)
    if not 1<=n<=3840 or meta.shape!=(n,16) or meta.dtype!=np.uint8:
        raise ValueError('bad superblock metadata')
    d=meta[:,:4].copy().view('<f2').astype('f8')
    if not np.isfinite(d).all():raise ValueError('nonfinite factors')
    sc,mn=_fields(meta)
    width=d[:,:1]*sc
    zero=np.divide(d[:,1:]*mn,width,out=np.full((n,8),7.),where=width!=0)
    group=np.searchsorted([6.5,7.5,8.5],zero,side='right').astype('u1')
    return np.broadcast_to(group.reshape(n,4,1,2),(n,4,32,2)).reshape(-1)


def pack_parent(blocks,encode):
    if blocks.ndim!=2 or blocks.shape[1]!=144:raise ValueError('wrong packed shape')
    meta=blocks[:,:16];ctx=parent_context(meta)
    b=blocks[:,16:].ravel();q=np.empty(2*b.size,'u1')
    q[::2]=(b>>2)&3;q[1::2]=b>>6
    m=zlib.compress(meta.T.tobytes(),6)
    return SIZE.pack(len(m))+m+encode(q,ctx)


def unpack_parent(body,n,decode):
    if type(n)!=int or not 1<=n<=3840 or len(body)<5:raise ValueError('bad parent')
    size,=SIZE.unpack_from(body)
    if not 0<size<=16*n+32 or 4+size>=len(body):raise ValueError('bad metadata length')
    d=zlib.decompressobj()
    try:raw=d.decompress(body[4:4+size],16*n+1)
    except zlib.error as exc:raise ValueError('bad packed metadata') from exc
    if len(raw)!=16*n or not d.eof or d.unused_data or d.unconsumed_tail:raise ValueError('bad metadata stream')
    meta=np.frombuffer(raw,'u1').reshape(16,n).T
    q=decode(parent_context(meta),body[4+size:])
    if q.dtype!=np.uint8 or q.shape!=(256*n,) or np.any(q>3):raise ValueError('bad high digits')
    return np.column_stack((meta,((q[::2]<<2)|(q[1::2]<<6)).reshape(n,128)))
