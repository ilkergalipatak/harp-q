"""Descriptive paired NLL contributions, not a causal attribution."""
import numpy as np


def partition(harp,control,target,delta):
    h,q,y,d=map(np.asarray,(harp,control,target,delta))
    if not h.size or any(x.shape!=h.shape for x in (q,y,d)) or not np.isfinite(d).all():
        raise ValueError('mismatched loss panel')
    if any(x.dtype.kind not in 'iu' or x.min()<0 or x.max()>=32000 for x in (h,q,y)):
        raise ValueError('bad token ids')
    a=h==y;b=q==y
    masks={'both_correct':a&b,'harp_only':a&~b,'q4_only':~a&b,
           'same_wrong':(~a)&(h==q),'different_wrong':(~a)&(~b)&(h!=q)}
    return {k:dict(n=int(m.sum()),sum=float(d[m].sum(dtype='f8'))) for k,m in masks.items()}
