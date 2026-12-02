"""Weight-only, fixed-index conditional W4 up oracle. Old HQV4 frames stay immutable."""
from hashlib import sha256
from struct import Struct
import numpy as np
from .integrity import crc32c
from .v4_prefix import BOOK
from .ffn_floor import contrast
from .channel_bands import LEAF

VBANK='234a55f4ab6a4ea541da01e58702712d42dc200b9fcad02c9b3671a93e2c7fd1'
HEADER=Struct('<8s32s32s32sI')
SIZE=528384
CAL_INPUT='420142e0abc4fdba309afab79d8eaef6000a9864701364ac601aab1439278c2f'
REPL_INPUT='14b8135ef582865e812fdf507ccd173edc08599cfae9865a76f5ed6307c88fde'
DEPTH={'v4':(30,2),'width60':(60,2),'width112':(112,2),'deep112':(112,112)}


def coverage_bill(width,deep):
    if (width,deep) not in DEPTH.values():raise ValueError('unregistered coverage')
    return 32*(3*width+deep)*LEAF


def up_vectors(base,child,rows,cols):
    if min(rows,cols)<=0 or cols%128 or len(base)!=rows*cols*36//128 or len(child)!=rows*cols*34//128:
        raise ValueError('invalid up stripe')
    n=rows*cols//128
    scale=np.frombuffer(child,'<f2',count=n).astype('f4')
    if not np.isfinite(scale).all() or (scale<0).any():raise ValueError('invalid child scale')
    return np.frombuffer(base,'u1',offset=4*n),np.frombuffer(child,'u1',offset=2*n),np.repeat(scale,32)


def accumulate(mass,moment,i,j,s,residual):
    if (i.dtype!=np.uint8 or j.dtype!=np.uint8 or i.ndim!=1 or i.shape!=j.shape or s.shape!=i.shape
        or residual.shape!=(len(i),4) or not np.isfinite(residual).all() or not np.isfinite(s).all() or (s<0).any()):
        raise ValueError('invalid sufficient statistics input')
    key=i.astype('i4')*256+j;x=s.astype('f8')
    mass+=np.bincount(key,x*x,minlength=65536)
    for col in range(4):moment[:,col]+=np.bincount(key,x*residual[:,col],minlength=65536)


def finish(mass,moment,n,prior):
    if (mass.shape!=(65536,) or moment.shape!=(65536,4) or prior.shape!=(256,4) or n<=0
        or not np.isfinite(mass).all() or np.min(mass)<0 or not np.isfinite(moment).all()):
        raise ValueError('invalid conditional accumulator')
    ridge=32*mass.sum()/n
    if ridge<=0:raise ValueError('empty signal')
    return ((moment.reshape(256,256,4)+ridge*prior.astype('f8'))/(mass.reshape(256,256,1)+ridge)).astype('<f2')


def encode_book(table):
    if table.shape!=(256,256,4) or table.dtype!=np.dtype('<f2') or not np.isfinite(table).all():
        raise ValueError('bad conditional dictionary')
    b=table.tobytes();head=HEADER.pack(b'HQCU0001',bytes.fromhex(BOOK),bytes.fromhex(VBANK),sha256(b).digest(),crc32c(b))
    return head+b+bytes(SIZE-len(head)-len(b))


def open_book(raw,pin):
    if len(raw)!=SIZE or sha256(raw).hexdigest()!=pin:raise ValueError('unbound conditional dictionary')
    t=np.frombuffer(raw,'<f2',count=256*256*4,offset=HEADER.size).reshape(256,256,4)
    if encode_book(t)!=raw:raise ValueError('wrong conditional book or padding')
    return t.copy()


def language_decision(scalar,vector,conditional):
    a=contrast(conditional,scalar);b=contrast(conditional,vector)
    return dict(conditional_vs_scalar=a,conditional_vs_v4=b,v4_vs_scalar=contrast(vector,scalar),
                advance=a['relative_ppl_pct']<=-.5 and max(a['half_ppl_pct'])<0
                and max(a['upper95_nll'],b['upper95_nll'])<0)


def replica_decision(scalar,vector,q4):
    a=contrast(vector,scalar);b=contrast(vector,q4)
    return dict(v4_vs_scalar=a,v4_vs_q4=b,scalar_vs_q4=contrast(scalar,q4),
                internal=a['relative_ppl_pct']<=-.5 and max(a['half_ppl_pct'])<0 and a['upper95_nll']<0,
                external=b['upper95_pct']<=1)
