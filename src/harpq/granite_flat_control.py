"""Research control only: one scale plane and one interleaved code per weight."""
from hashlib import sha256
import numpy as np


def geometry(shape,bits):
    if (len(shape)!=2 or any(type(d)!=int or d<=0 or d%128 for d in shape)
            or bits not in (6,8)):raise ValueError('not a flat expert image')
    n=shape[0]*shape[1]
    return n//16+n*bits//8


def encode(weights,bits):
    x=np.asarray(weights,dtype='<f4');geometry(x.shape,bits)
    if not np.isfinite(x).all():raise ValueError('nonfinite weight')
    g=x.reshape(-1,32);s=(np.abs(g).max(1,keepdims=True)/127).astype('<f2')
    sf=s.astype('f4')
    if not np.isfinite(sf).all():raise ValueError('scale overflow')
    q=np.rint(np.abs(g)/np.where(sf>0,sf,1)).clip(0,127).astype('u1')
    code=((np.signbit(g).astype('u1')<<7)|q)>>(8-bits)
    if bits==6:
        a,b,c,d=code.reshape(-1,4).T
        code=np.stack((a|(b<<6),(b>>2)|(c<<4),(c>>4)|(d<<2)),axis=1)
    return s.tobytes()+code.tobytes()


def decode(raw,shape,stored,used):
    if used not in (6,8) or used>stored or len(raw)!=geometry(shape,stored):raise ValueError('wrong image')
    n=shape[0]*shape[1];scale=np.frombuffer(raw,'<f2',count=n//32).astype('f4')[:,None]
    if not np.isfinite(scale).all() or (scale<0).any():raise ValueError('bad scale')
    code=np.frombuffer(raw,'u1',offset=n//16)
    if stored==6:
        a,b,c=code.reshape(-1,3).T
        code=np.stack((a&63,(a>>6)|((b&15)<<2),(b>>4)|((c&3)<<4),c>>2),axis=1)
    code=(code.reshape(-1,32)>>(stored-used))
    sign=1<<(used-1);width=1<<(8-used)
    level=(code&(sign-1)).astype('f4')*width+(width-1)*.5
    return (np.where(code>=sign,-scale,scale)*level).reshape(shape)


def checked(raw,entry,checksum):
    if [len(raw),sha256(raw).hexdigest(),checksum(raw)]!=entry:
        raise ValueError('flat image size, SHA-256 or CRC32C mismatch')


def verify_call(row,layer,expert,rank,part,mode,digest):
    from .granite_progressive import name_for
    from .granite_rtn_wire import projection_bill
    used=8 if rank<2 else 6
    if mode=='progressive':n=used//2;f,h=projection_bill(part,n)
    elif mode in ('single','dual'):
        n=1;f=h=geometry((1024,1024 if part=='input' else 512),8 if mode=='single' else used)
    else:raise ValueError('unexpected reader')
    if (len(bytes.fromhex(digest))!=32 or
            row!=[name_for(layer,expert,part),used,n,f,h,digest]):
        raise ValueError('different weight, rank, requested extent or upload')
    return [n,f,h]
