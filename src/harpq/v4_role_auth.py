"""Bind actual live io_uring slab offsets to the selected, prefix-ordered V4 terms."""
import numpy as np
from .channel_bands import LEAF


def layout(layer,up,ids,valid,pending):
    if (not 0<=layer<32 or len(ids)!=(20 if up else 60) or len(set(ids))!=len(ids)
            or min(ids)<0 or max(ids)>=112 or valid.shape!=(10752,) or valid.dtype!=bool):
        raise ValueError('invalid V4 role state')
    groups=[];depths=[]
    for rank,k in sorted(enumerate(ids),key=lambda x:x[1]):
        for t in range(1+int(not up and rank<12)):
            groups.append(k);depths.append(t)
    k=np.array(groups,'i4');t=np.array(depths,'i4');j=int(not up)
    keys=3*(112*layer+k)+j+t;miss=~valid[keys];physical=4*k+j+t
    actual=[]
    for (off,n),dest in pending.items():
        if off%LEAF or n not in (LEAF,2*LEAF) or dest!=len(actual)*LEAF:raise ValueError('wrong slab geometry')
        actual.extend(range(off//LEAF,(off+n)//LEAF))
    if not np.array_equal(actual,physical[miss]):raise ValueError('different physical request')
    sources=np.full(len(keys),-1,'i4');sources[miss]=np.arange(len(actual))
    return keys,k,t,sources,np.ascontiguousarray(physical[miss])
