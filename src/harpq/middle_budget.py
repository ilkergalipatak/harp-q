"""Optimal fixed purchase table for two physical prices and additive fit losses."""
import numpy as np


def alloc(price, value, cap):
    if (price.ndim!=1 or price.shape!=value.shape or price.dtype.kind not in "iu"
            or cap<0 or not np.isfinite(value).all() or (value<0).any()):
        raise ValueError("invalid budget problem")
    costs=np.unique(price)
    if len(costs)!=2 or costs[0]<=0: raise ValueError("expected two native stage prices")
    rank=[];v=[]
    for c in costs:
        ids=np.flatnonzero(price==c)
        ids=ids[np.argsort(-value[ids],kind="stable")]
        rank.append(ids);v.append(np.r_[0.,value[ids].cumsum(dtype=np.float64)])
    c,d=map(int,costs);best=None
    for x in range(min(len(rank[0]),cap//c)+1):
        y=min(len(rank[1]),(cap-x*c)//d)
        key=(v[0][x]+v[1][y],-x*c-y*d,-x)
        if best is None or key>best[0]:best=key,x,y
    _,x,y=best;out=np.zeros(price.size,bool)
    out[rank[0][:x]]=True;out[rank[1][:y]]=True
    return out
