"""Frozen Granite disk-only bottom-two rule: depths follow router order, never sorted expert ID."""
import numpy as np
from .granite_six_plus_two import tape
from .granite_compact_pair import lengths
from .granite_progressive import quality_delta


def depths(ranked,slots):
    ids=np.asarray(ranked);slots=np.asarray(slots)
    if (ids.ndim<2 or ids.shape[-1]!=8 or slots.shape!=(ids.shape[-2],32) or
            not np.issubdtype(ids.dtype,np.integer) or not np.isin(slots,(0,1,2)).all()
            or not ((ids>=0)&(ids<32)).all() or (np.diff(np.sort(ids.astype('i8'),-1),axis=-1)==0).any()):
        raise ValueError('invalid route or slot map')
    d=np.full(ids.shape,3,'u1');d[...,:2]=4
    dest=slots[np.arange(slots.shape[0])[:,None],ids[...,-2:]]
    d[...,-2:]=np.where(dest==0,2,3)
    return d


def charge(ranked,slots):
    d=depths(ranked,slots);base=tape(ranked,slots)
    low=np.take_along_axis(d==2,np.argsort(ranked,axis=-1),axis=-1)
    if not np.all(base[...,0,7][low]==0):raise ValueError('incorrect downgrade of a retained prefix')
    file=base[...,5];dma=base[...,6];saving=low[...,None]*np.array(lengths(2),'i8')
    def bill(f,h):
        return np.stack(((f.sum(-1)>0).sum((-2,-1)),f.sum((-3,-2,-1)),h.sum((-3,-2,-1))),axis=-1)
    return dict(control=bill(file,dma),candidate=bill(file-saving,dma-saving),w4_pairs=low.sum((-2,-1)))


def decision(old,new,old_reads,new_reads):
    return old>0 and 0<new and 100*int(new)<=95*int(old) and old_reads==new_reads


def verify_masks(ranked,slots,low,high):
    d=depths(ranked,slots)
    for wanted,applied in ((2,low),(4,high)):
        bits=((d==wanted)*(1<<np.arange(8))).sum(-1)
        if applied.shape!=(2,*bits.shape) or not (applied==bits[None]).all():
            raise ValueError('projection depth witness differs from live routing rule')


def language_decision(loss,dynamic,bf16):
    r={k:quality_delta(loss,ref,64) for k,ref in (('dynamic',dynamic),('bf16',bf16))}
    return dict(**r,passes=all(v['pass_1pct'] for v in r.values()))
