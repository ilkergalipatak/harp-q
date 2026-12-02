"""Experimental optional affine FFN correction, paid with two joint leaves."""
from hashlib import sha256
from struct import Struct
import numpy as np
from .channel_bands import LEAF
from .integrity import crc32c

PAGE=2*LEAF
HEAD=Struct('<8sII32s32sI')
SHAPES=((4096,16),(16,4096),(4096,))


def fit_patch(x,error,rank):
    x,e=(np.asarray(v,'f8') for v in (x,error))
    if (x.ndim!=2 or e.shape!=x.shape or not 0<rank<min(x.shape)
            or not np.isfinite(x).all() or not np.isfinite(e).all()):
        raise ValueError('invalid correction observations')
    xm=x.mean(0);em=e.mean(0);xc=x-xm;ec=e-em
    vals,u=np.linalg.eigh(ec@ec.T);vals=vals[-rank:];u=u[:,-rank:]
    b=((u.T@ec)/np.sqrt(np.maximum(vals,1e-30))[:,None])
    b[vals<=max(float(vals[-1])*1e-12,1e-30)]=0
    sign=np.sign(b[np.arange(rank),np.argmax(abs(b),axis=1)])
    b*=sign[:,None]
    gram=xc@xc.T;ridge=.1*np.trace(gram)/len(x)
    if ridge<=0:a=np.zeros((x.shape[1],rank))
    else:
        gram.flat[::len(x)+1]+=ridge
        a=xc.T@np.linalg.solve(gram,ec@b.T)
    c=em-(xm@a)@b
    factors=tuple(v.astype('<f2') for v in (a,b,c))
    if not all(np.isfinite(v).all() for v in factors):raise ValueError('FP16 overflow')
    return factors


def frame(layer,bank,*factors):
    if (type(layer)!=int or not 0<=layer<32 or len(bytes.fromhex(bank))!=32 or
            tuple(v.shape for v in factors)!=SHAPES or
            any(v.dtype!=np.dtype('<f2') or not np.isfinite(v).all() for v in factors)):
        raise ValueError('wrong block correction')
    body=b''.join(v.tobytes() for v in factors)
    raw=HEAD.pack(b'HQBP0001',layer,16,bytes.fromhex(bank),sha256(body).digest(),crc32c(body))+body
    return raw+bytes(PAGE-len(raw))


def unframe(raw,layer,bank):
    if len(raw)!=PAGE:raise ValueError('incomplete block correction')
    at=HEAD.size;out=[]
    for shape in SHAPES:
        n=int(np.prod(shape));out.append(np.frombuffer(raw,'<f2',count=n,offset=at).reshape(shape));at+=2*n
    if frame(layer,bank,*out)!=raw:raise ValueError('wrong correction parent, payload or padding')
    return out


def verdict(rows):
    keys=('incumbent','donor','bias','patch');layers=(0,10,21,31)
    if set(rows)!={str(i) for i in layers} or any(set(r)!=set(keys) for r in rows.values()):
        raise ValueError('wrong sentinel or ablation')
    a=np.array([[rows[str(i)][k] for k in keys] for i in layers],'f8')
    if (a.shape!=(4,4,8) or not np.isfinite(a).all() or np.any(a<0)
            or (a[:,0].sum(1)<=0).any()):raise ValueError('expected four by eight held-out error totals')
    totals=a.sum((0,2));ratios=a.sum(2)/a[:,0].sum(1)[:,None]
    wins=int(np.sum(ratios[:,3]<1));pooled=1-totals[3]/totals[0]
    return dict(advance=bool(wins>=3 and pooled>=.05),improved= wins,pooled_reduction=float(pooled),
                pooled_ratios=dict(zip(keys,(totals/totals[0]).tolist())),
                layer_ratios={str(i):dict(zip(keys,v.tolist())) for i,v in zip(layers,ratios)},
                heldout_row_wins=(a[:,3]<a[:,0]).sum(1).tolist())


def patch_layers(rows):
    if set(rows)!={str(i) for i in range(32)}:raise ValueError('incomplete selection panel')
    chosen=[]
    for i in range(32):
        a,b=(np.asarray(rows[str(i)][k],'f8') for k in ('incumbent','patch'))
        if any(v.shape!=(8,) or not np.isfinite(v).all() or np.any(v<0) for v in (a,b)):
            raise ValueError('invalid layer calibration errors')
        if b.sum()<a.sum() and np.count_nonzero(b<a)>=6:chosen.append(i)
    return chosen
