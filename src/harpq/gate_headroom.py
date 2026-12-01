"""Frozen fixed-original-tape BF16 gate intervention on the development panel."""
import numpy as np


def verdict(candidate,control):
    a,b=(np.asarray(x,'f8') for x in (candidate,control))
    if any(x.shape!=(64,64) or not np.isfinite(x).all() or x.min()<0 for x in (a,b)):
        raise ValueError('expected paired 64 x 64 target losses')
    draws=np.random.Generator(np.random.PCG64(620473)).integers(0,64,(10000,64))
    result={}
    for k,s in [('prefill',slice(0,16)),('suffix',slice(16,64))]:
        diff=(a[:,s]-b[:,s]).mean(1)
        lo,hi=map(float,np.quantile(diff[draws].mean(1),[.025,.975]))
        result[k]=dict(mean=float(diff.mean()),ci95=[lo,hi],windows=diff.tolist(),
            wins=int((diff<0).sum()),decision='benefit' if hi<0 else 'harm' if lo>0 else 'unresolved')
    return result
