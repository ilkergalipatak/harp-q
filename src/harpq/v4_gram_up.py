"""Offline four-channel geometry; decoder remains the original V4 table lookup."""
import numpy as np


def metric(x):
    x=np.asarray(x)
    if x.ndim!=2 or not x.size or x.shape[1]%4 or not np.isfinite(x).all():
        raise ValueError('invalid fit activations')
    cov=np.zeros((x.shape[1]//4,4,4),'f8')
    for i in range(0,len(x),128):
        g=x[i:i+128].astype('f8').reshape(-1,len(cov),4).transpose(1,2,0)
        cov+=g@g.swapaxes(1,2)
    scale=np.diagonal(cov,axis1=1,axis2=2).mean()
    if not np.isfinite(scale) or scale<=0:raise ValueError('zero fit energy')
    return (.9*cov/scale+.1*np.eye(4)).astype('<f4')


def energy(residual,grams):
    v=np.asarray(residual,dtype='f8');g=np.asarray(grams,dtype='f8')
    if v.ndim<2 or v.shape[-1]!=4 or g.shape!=(v.shape[-2],4,4):
        raise ValueError('wrong metric geometry')
    return float(np.einsum('...ki,kij,...kj->',v,g,v,optimize=True))


def refine_group(x,grams,cb,initial_scale,initial_ids):
    """Slow independent reference: enumerate actual 4-D error vectors in FP64."""
    x,g,cb=(np.asarray(v,'f8') for v in (x,grams,cb))
    sc=best_s=np.float16(initial_scale);best=np.asarray(initial_ids).copy()
    lowest=energy(x-sc*cb[best],g)
    for _ in range(3):
        e=x[:,None,:]-float(sc)*cb
        ids=np.einsum('kci,kij,kcj->kc',e,g,e).argmin(1)
        q=cb[ids];den=energy(q,g);num=np.einsum('ki,kij,kj->',x,g,q)
        sc=np.float16(np.clip(num/max(den,1e-30),0,65504))
        score=energy(x-float(sc)*q,g)
        if score<lowest:best_s,best,lowest=sc,ids.copy(),score
    return best_s,best
