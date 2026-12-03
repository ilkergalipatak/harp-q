"""Commit only the current layer's purchases; forecast later values using fit data."""
import numpy as np


def current(price, fit, now, cap, alloc):
    if (price.ndim!=2 or fit.shape!=price.shape or now.shape!=(price.shape[1],)
            or price.dtype.kind not in "iu" or (price<=0).any() or cap<0 or
            not np.isfinite(fit).all() or not np.isfinite(now).all() or (fit<0).any() or (now<0).any()):
        raise ValueError("invalid current-layer budget")
    value=fit.copy();value[0]=now
    if np.all(price==price[0,0]):
        count=min(value.size,cap//int(price[0,0]))
        chosen=np.zeros(value.size,bool)
        chosen[np.argsort(-value.ravel(),kind="stable")[:count]]=True
    else:
        chosen=alloc(price.ravel(),value.ravel(),cap)
    return chosen.reshape(price.shape)[0].copy()


def buy(price, fit, obs, cap, alloc=None):
    if alloc is None:
        from .middle_budget import alloc
    if obs.shape!=price.shape or fit.shape!=price.shape:raise ValueError("incompatible layer/group inputs")
    result=np.empty(price.shape,bool)
    for i in range(len(price)):
        result[i]=current(price[i:],fit[i:],obs[i],cap,alloc)
        cap-=int(price[i,result[i]].sum())
    return result
