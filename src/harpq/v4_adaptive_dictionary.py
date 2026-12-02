"""Role-boundary clairvoyant ceiling and demand-only, window-local online dictionary."""
import numpy as np


def _indices(group,size):
    a=np.asarray(group)
    if a.ndim!=1 or a.dtype.kind not in 'iu' or np.any(a<0) or np.any(a>=size) or np.unique(a).size!=a.size:
        raise ValueError('invalid or duplicate frame ID')
    return a.astype(np.intp,copy=False)


def _earliest(ids,time,cap):
    if ids.size<=cap:return ids
    # Equal next-role times are equally valuable; key tie-break stabilizes the witness.
    return ids[np.argpartition(time[ids]*(len(time)+1)+ids,cap-1)[:cap]]


def oracle_hits(batches,warm,cap,size):
    if not 0<cap<=size:raise ValueError('capacity')
    roles=[_indices(x,size) for x in batches];future=np.full(size,len(roles),dtype=np.int64)
    after=[None]*len(roles)
    for i in range(len(roles)-1,-1,-1):
        z=roles[i];after[i]=future[z];future[z]=i
    seen=_indices(np.array(sorted(warm),dtype=np.int64),size)
    cache=_earliest(seen,future,cap);inside=np.zeros(size,bool);inside[cache]=True
    hits=[]
    for i,z in enumerate(roles):
        present=inside[z];hits.append(int(present.sum()));future[z]=after[i]
        permitted=np.concatenate((cache,z[~present]))
        inside[cache]=False;cache=_earliest(permitted,future,cap);inside[cache]=True
    return hits


def causal_hits(tokens,prior,prior_tokens,cap,adaptive):
    prior=np.asarray(prior)
    if (prior.ndim!=1 or prior.dtype.kind not in 'iu' or not 0<cap<=len(prior) or
        prior_tokens<=0 or np.any(prior<0) or np.any(prior>prior_tokens)):
        raise ValueError('invalid historical counts')
    size=len(prior);key=np.arange(size,dtype=np.int64);score=8*prior.astype(np.int64)
    def target():
        order=key-score*(size+1)
        mask=np.zeros(size,bool);mask[np.argpartition(order,cap-1)[:cap]]=True
        return mask
    desired=target();resident=np.zeros(size,bool);hits=[];evictions=[]
    for token in tokens:
        ids=_indices(token,size);hits.append(int(resident[ids].sum()))
        resident[ids]=desired[ids]
        if adaptive:
            score[ids]+=prior_tokens;desired=target()
        evictions.append(int((resident & ~desired).sum()))
        resident &= desired
    return np.array(hits),np.array(evictions)
