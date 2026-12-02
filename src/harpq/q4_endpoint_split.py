"""Private stripe-price experiment, not a serving format: exact high/low Q4_K planes."""
import zlib
import numpy as np


def _pack(v):
    return (v[:,::2]|(v[:,1::2]<<4)).tobytes()


def _unpack(buf,n,width=64):
    a=np.frombuffer(buf,'u1').reshape(n,width);v=np.empty((n,width*2),'u1')
    v[:,::2]=a&15;v[:,1::2]=a>>4
    return v


def split(blocks):
    if blocks.dtype!=np.uint8 or blocks.ndim!=2 or blocks.shape[1]!=144 or not 0<len(blocks)<=2048:
        raise ValueError('expected at most one stripe of Q4_K blocks')
    q=blocks[:,16:];hi=((q>>2)&3)|((q>>4)&12);lo=(q&3)|((q>>2)&12)
    return zlib.compress(blocks[:,:16].T.tobytes()+_pack(hi),6),_pack(lo)


def _base(p,n,meta_bytes=16):
    stride=meta_bytes+64
    if type(n) is not int or not 1<=n<=2048 or len(p)>n*stride+512:raise ValueError('invalid stripe count/size')
    d=zlib.decompressobj()
    try:raw=d.decompress(p,stride*n+1)
    except zlib.error as exc:raise ValueError('invalid base stream') from exc
    if len(raw)!=stride*n or not d.eof or d.unused_data or d.unconsumed_tail:raise ValueError('wrong base length')
    meta=np.frombuffer(raw,'u1',count=meta_bytes*n).reshape(meta_bytes,n).T.copy()
    v=_unpack(memoryview(raw)[meta_bytes*n:],n)
    return meta,((v&3)<<2)|((v&12)<<4)


def restore(p,c,n):
    meta,hi=_base(p,n)
    if len(c)!=64*n:raise ValueError('wrong child length')
    v=_unpack(c,n);return np.column_stack((meta,hi|(v&3)|((v&12)<<2)))


def midpoint(p,n):
    meta,hi=_base(p,n);d=meta[:,:4].copy().view('<f2').astype('f4')
    sc,mn=_fields(meta)
    return _values(d,sc.astype('f4'),mn.astype('f4'),hi,n)


def _fields(meta):
    a,b,c=np.hsplit(meta[:,4:16],3)
    return np.column_stack((a&63,(c&15)|((a>>6)<<4))),np.column_stack((b&63,(c>>4)|((b>>6)<<4)))


def _values(d,sc,mn,hi,n):
    v=hi.reshape(n,4,32);g=np.stack((v&15,v>>4),axis=2).reshape(n,8,32).astype('f4')+1.5
    return ((d[:,:1]*sc)[:,:,None]*g-(d[:,1:]*mn)[:,:,None]).reshape(n,256)


def split_affine(blocks):
    if blocks.ndim!=2 or blocks.shape[1]!=144 or blocks.dtype!=np.uint8 or not 0<len(blocks)<=2048:
        raise ValueError('bad Q4_K input')
    sc,mn=_fields(blocks);q=blocks[:,16:]
    meta=np.column_stack((blocks[:,:4],(sc>>2)|((mn>>2)<<4)))
    parent=zlib.compress(meta.T.tobytes()+_pack(((q>>2)&3)|((q>>4)&12)),6)
    return parent,_pack((sc&3)|((mn&3)<<2))+_pack((q&3)|((q>>2)&12))


def restore_affine(p,c,n):
    meta,hi=_base(p,n,12)
    if len(c)!=68*n:raise ValueError('wrong affine child length')
    lo=_unpack(memoryview(c)[:4*n],n,4);fields=meta[:,4:]
    s=((fields&15)<<2)|(lo&3);m=((fields>>4)<<2)|(lo>>2)
    q=_unpack(memoryview(c)[4*n:],n)
    return np.column_stack((meta[:,:4],s[:,:4]|((s[:,4:]&48)<<2),m[:,:4]|((m[:,4:]&48)<<2),
                            (s[:,4:]&15)|((m[:,4:]&15)<<4),hi|(q&3)|((q&12)<<2)))


def midpoint_affine(p,n):
    meta,hi=_base(p,n,12);d=meta[:,:4].copy().view('<f2').astype('f4')
    fields=meta[:,4:];sc=((fields&15)<<2).astype('f4')+1.5;mn=((fields>>4)<<2).astype('f4')+1.5
    return _values(d,sc,mn,hi,n)


def paid_values(raw):
    n=len(raw)
    if raw.shape!=(n,144) or raw.dtype!=np.uint8:raise ValueError('wrong Q4_K block geometry')
    sc,mn=_fields(raw);d=raw[:,:4].copy().view('<f2').astype('f4')
    q=raw[:,16:].reshape(n,4,32);v=np.stack((q&15,q>>4),axis=2).reshape(n,8,32)
    return ((d[:,:1]*sc)[:,:,None]*v-(d[:,1:]*mn)[:,:,None]).reshape(n,256)
