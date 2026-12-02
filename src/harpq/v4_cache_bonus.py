"""Use only previous paid hits in this window; axis 1 is strictly causal time."""
import numpy as np


def choose(rank,base,hot,allowed=None,*,limit=4):
    if (rank.ndim!=3 or rank.dtype!=np.uint8 or hot.shape!=(rank.shape[-1],) or hot.dtype!=bool
            or not 0<base<=hot.size or limit<0 or not (np.sort(rank,axis=-1)==np.arange(hot.size)).all()):
        raise ValueError('invalid ordered cache geometry')
    paid=np.zeros(rank.shape,bool);np.put_along_axis(paid,rank[:,:,:base],True,axis=-1)
    prev=np.zeros_like(paid);prev[:,1:]=np.maximum.accumulate(paid[:,:-1],axis=1)&hot
    candidates=prev&~paid
    if allowed is not None:
        if allowed.dtype!=bool or allowed.shape!=paid.shape or (paid&~allowed).any():raise ValueError('missing ancestor')
        candidates &= allowed
    ranked=np.take_along_axis(candidates,rank,axis=-1)
    bonus=np.zeros_like(paid)
    np.put_along_axis(bonus,rank,ranked&(ranked.cumsum(axis=-1)<=limit),axis=-1)
    return paid|bonus,paid&~prev,bonus
