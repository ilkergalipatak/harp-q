"""Ordered packet interventions and paired diagnostic on the sealed qleaf training fit."""
import numpy as np


def decode_tape(raw,shape,bands,width,perm=None):
    if len(shape)!=3 or min(shape)<=0 or not 0<shape[-1]<=bands or width<=0 or len(raw)!=2*np.prod(shape):
        raise ValueError('bad tape length or geometry')
    ids=np.frombuffer(raw,'<u2').reshape(shape)
    if ids.max()>=bands or np.any(np.diff(np.sort(ids,axis=-1),axis=-1)==0):
        raise ValueError('duplicate or out-of-range packet')
    keep=np.zeros((*shape[:-1],bands),bool)
    np.put_along_axis(keep,ids,True,axis=-1)
    keep=keep.repeat(width,axis=-1)
    if perm is not None:
        if np.asarray(perm).dtype.kind not in 'iu' or not np.array_equal(np.sort(perm),np.arange(bands*width)):
            raise ValueError('bad physical permutation')
        keep=keep[...,np.argsort(perm)]
    return ids,keep


def coupled(x,low,high,reference,keep):
    """Independent FP64 witness on explicit selected and omitted columns."""
    x,l,h,r=[np.asarray(z,'f8') for z in (x,low,high,reference)]
    k=np.asarray(keep)
    if (x.ndim!=1 or k.dtype!=bool or k.shape!=x.shape or l.ndim!=2 or l.shape[1]!=len(x)
        or r.shape!=l.shape or h.shape!=l.shape or not all(np.isfinite(z).all() for z in (x,l,h,r))):
        raise ValueError('incompatible down projection')
    return dict(control=np.where(k,h,l)@x,selected=np.where(k,r,l)@x,
                omitted=np.where(k,h,r)@x,exact=r@x,full_upper=h@x)


def headroom(control,intervention):
    c,b=[np.asarray(v,'f8') for v in (control,intervention)]
    if c.shape!=(32,64) or b.shape!=c.shape or not np.isfinite([b,c]).all() or min(b.min(),c.min())<0:
        raise ValueError('expected finite target losses for 32 matched windows')
    ix=np.random.default_rng(620482).integers(0,32,(10000,32))
    out={}
    for phase,s in [('first16',slice(16)),('suffix',slice(16,None))]:
        d=(b[:,s]-c[:,s]).mean(1)
        lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
        out[phase]=dict(relative_ppl_pct=(100*np.expm1([d.mean(),lo,hi])).tolist(),
                        wins=int((d<0).sum()),direction='benefit' if hi<0 else 'harm' if lo>0 else 'unresolved')
    return out


def split(control,selected,omitted,exact):
    from .down_leaf_gain import attribution
    z=attribution(control,selected,omitted,exact)
    labels=dict(early_mnat='selected_mnat',last_mnat='omitted_mnat',
                difference_mnat='selected_minus_omitted_mnat')
    return {p:{labels.get(k,k):v for k,v in row.items()} for p,row in z.items()}
