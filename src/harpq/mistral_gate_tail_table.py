"""Research-only 2+2 nested table for the tail of a sealed W4 gate anchor."""
import numpy as np
from .anchor_packets import _pack,decode_stripe,length
from .mistral_cells import _digits

BINS=32*512+1


def histogram():
    return np.zeros((2,8,BINS),'f8')


def anchor(parts,cols):
    if len(parts)<2 or any(len(p)!=length(cols,i) for i,p in enumerate(parts[:2])):
        raise ValueError('incomplete W4')
    s=np.frombuffer(parts[0],'<f2',cols).astype('f4')[:,None]
    if not np.isfinite(s).all() or (s<0).any():raise ValueError('invalid scale')
    hi=_digits(parts[0],2*cols)
    return hi>=2,((hi&1)*4+_digits(parts[1])),s


def observation(w,parts):
    if w.ndim!=2 or w.shape[0]!=128 or w.dtype!=np.float32 or not np.isfinite(w).all():raise ValueError('invalid stripe')
    sign,q,s=anchor(parts,w.shape[1]);g=w.reshape(-1,128)
    if not np.array_equal(sign,np.signbit(g)):raise ValueError('incorrect sign plane')
    r=np.divide(np.abs(g).astype('f8'),s,out=np.zeros_like(g,dtype='f8'),where=s!=0)
    if r.max()>32:raise ValueError('normalized value outside registered grid')
    return q,s,r


def add(h,w,parts):
    q,s,r=observation(w,parts)
    k=(q.astype('i4')*BINS+np.rint(r*512).astype('i4')).ravel()
    v=np.broadcast_to(np.square(s,dtype='f8'),r.shape)
    for i,m in enumerate((v,v*r)):
        h[i]+=np.bincount(k,weights=m.ravel(),minlength=8*BINS).reshape(8,BINS)


def nearest(values,centers):
    return np.abs(values[...,None]-centers).argmin(axis=-1)


def centroids(x,weight,fallback):
    if not x.size:return np.full(4,fallback,'<f2')
    acc=np.cumsum(weight);idx=np.searchsorted(acc,acc[-1]*(np.arange(4)+.5)/4)
    cent=x[idx].copy()
    for _ in range(24):
        codes=nearest(x,cent)
        w=np.bincount(codes,weight,minlength=4);m=np.bincount(codes,weight*x,minlength=4)
        cent=np.divide(m,w,out=cent.copy(),where=w>0)
    return cent.astype('<f2')


def fit_table(h):
    if h.shape!=(2,8,BINS) or not np.isfinite(h).all() or (h<0).any():raise ValueError('bad histogram')
    table=np.empty((8,20),'<f2')
    for q in range(8):
        mask=h[0,q]>0;weight=h[0,q,mask];x=h[1,q,mask]/weight
        p=centroids(x,weight,q);table[q,:4]=p;branch=nearest(x,p)
        for i in range(4):
            subset=branch==i
            table[q,4+4*i:8+4*i]=centroids(x[subset],weight[subset],p[i])
    return table


def tails(w,parts,table):
    q,_,r=observation(w,parts)
    parent=nearest(r,table[q,:4])
    child=nearest(r,table[:,4:].reshape(8,4,4)[q,parent])
    return _pack(parent),_pack(child)


def reconstruct(parts,cols,table):
    if len(parts)<=2:return decode_stripe(parts,cols)
    if (len(parts)>4 or any(len(p)!=length(cols,i) for i,p in enumerate(parts))
            or table.shape!=(8,20) or table.dtype!=np.dtype('<f2') or not np.isfinite(table).all()):
        raise ValueError('invalid nested gate table or incomplete prefix')
    sign,q,s=anchor(parts,cols);parent=_digits(parts[2])
    ix=parent if len(parts)==3 else 4+4*parent+_digits(parts[3])
    value=table[q,ix].astype('f4')
    return (np.where(sign,-value,value)*s).reshape(128,cols)
