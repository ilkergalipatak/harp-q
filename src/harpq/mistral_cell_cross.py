"""Teacher-forced interventions on the actual selected weight rows; not a serving policy."""
import numpy as np


def membership(ranks,bands):
    v=np.asarray(ranks)
    if (v.ndim<2 or not v.size or v.dtype.kind not in 'iu' or v.min()<0 or v.max()>=bands
            or np.any(np.diff(np.sort(v,axis=-1),axis=-1)==0)):raise ValueError('invalid ranked band IDs')
    x=np.zeros((*v.shape[:-1],bands),bool);np.put_along_axis(x,v,True,axis=-1)
    return x


def original_mask(ranks,permutation):
    p=np.asarray(permutation)
    if p.ndim!=1 or len(p)%32 or not np.array_equal(np.sort(p),np.arange(len(p))):raise ValueError('invalid channel order')
    return membership(ranks,len(p)//32)[...,np.argsort(p)//32]


def route_counts(old,new,bands=448):
    if old.shape!=new.shape:raise ValueError('unpaired positions')
    a,b=membership(old,bands),membership(new,bands)
    same=(a==b).all(-1);ordered=(old==new).all(-1)
    return dict(sites=same.size,unchanged=int(ordered.sum()),order_only=int((same&~ordered).sum()),
                set_changed=int((~same).sum()),replaced=int((a&~b).sum()))


def decompose(old_old,new_old,old_new,new_new):
    a,b,c,d=(np.asarray(v,'f8') for v in (old_old,new_old,old_new,new_new))
    if any(x.shape!=(64,) or not np.isfinite(x).all() for x in (a,b,c,d)):raise ValueError('64 paired windows')
    draws=np.random.default_rng(620473).integers(0,64,(10000,64));out={}
    for key,v in dict(weight_old_route=b-a,route_old_weight=c-a,weight_new_route=d-c,
                      route_new_weight=d-b,interaction=d-b-c+a,weight_average=(b-a+d-c)/2,
                      route_average=(c-a+d-b)/2,total=d-a).items():
        out[key]=dict(mean=float(v.mean()),ci95=np.quantile(v[draws].mean(1),[.025,.975]).tolist())
    return out
