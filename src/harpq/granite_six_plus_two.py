"""Two-level flat-code control for Granite; not a replacement for the four-stage format."""
import numpy as np
from .granite_flat_control import geometry


def split_w8(raw,shape):
    if len(raw)!=geometry(shape,8):raise ValueError('invalid W8 length')
    scales=shape[0]*shape[1]//16
    code=np.frombuffer(raw,'u1',offset=scales).reshape(-1,4)
    a,b,c,d=(code>>2).T
    base=np.stack((a|(b<<6),(b>>2)|(c<<4),(c>>4)|(d<<2)),axis=1)
    a,b,c,d=(code&3).T
    return raw[:scales]+base.tobytes(),(a|(b<<2)|(c<<4)|(d<<6)).tobytes()


def join_w8(base,tail,shape):
    if len(base)!=geometry(shape,6) or len(tail)!=geometry(shape,8)-len(base):
        raise ValueError('invalid W6 base or two-bit suffix')
    scales=shape[0]*shape[1]//16
    a,b,c=np.frombuffer(base,'u1',offset=scales).reshape(-1,3).T
    hi=np.stack((a&63,(a>>6)|((b&15)<<2),(b>>4)|((c&3)<<4),c>>2),axis=1)
    tail=np.frombuffer(tail,'u1')
    lo=np.stack([tail>>k&3 for k in (0,2,4,6)],axis=1)
    return base[:scales]+((hi<<2)|lo).tobytes()


def projection_traffic(shape,bits,tier):
    """0 = no retained prefix, 1 = W6 in GPU memory, 2 = W6 in RAM."""
    if bits not in (6,8) or tier not in (0,1,2):raise ValueError('invalid split-bank request')
    base=geometry(shape,6);used=geometry(shape,bits)
    return used-(base if tier else 0),used-(base if tier==1 else 0)


def tape(ranked,slots):
    ranked=np.asarray(ranked);slots=np.asarray(slots)
    if (ranked.ndim!=4 or ranked.shape[-1]!=8 or not np.issubdtype(ranked.dtype,np.integer)
            or slots.shape!=(ranked.shape[2],32) or not np.isin(slots,(0,1,2)).all()
            or not ((ranked>=0)&(ranked<32)).all()):
        raise ValueError('invalid routes or placement')
    sorted_ids=np.sort(ranked,axis=-1)
    if (np.diff(sorted_ids,axis=-1)==0).any():raise ValueError('duplicate routed expert')
    li=np.arange(ranked.shape[2])[:,None]
    price=np.asarray([[[projection_traffic((1024,c),bits,t) for c in (1024,512)]
                       for t in range(3)] for bits in (6,8)])
    rows=np.empty((*ranked.shape,2,8),'i8')
    for req,positions in enumerate(ranked):
        held=np.zeros(slots.shape,dtype='i8')
        for t,rank in enumerate(positions):
            ids=sorted_ids[req,t];hi=((ids[:,:,None]==rank[:,None,:2]).any(axis=-1)).astype('i8')
            prior=held[li,ids];out=rows[req,t]
            out[...,0]=li[:,:,None];out[...,1]=ids[:,:,None];out[...,2]=[0,1]
            out[...,3:5]=(3+hi)[:,:,None,None];out[...,5:7]=price[hi,prior];out[...,7]=prior[:,:,None]
            held[li,ids]=slots[li,ids]
    return rows
