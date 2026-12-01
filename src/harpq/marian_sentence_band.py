"""Causal first-band agreement and the best constant-on-sentence tape ceiling."""
import numpy as np


def counts(routes,ends,fixed):
    routes,fixed,ends=map(np.asarray,(routes,fixed,ends))
    if (routes.ndim!=2 or routes.shape[0]!=6 or fixed.shape!=(6,) or ends.ndim!=1 or not len(ends)
            or not all(np.issubdtype(a.dtype,np.integer) for a in (routes,fixed,ends)) or
            not np.isin(routes,range(8)).all() or not np.isin(fixed,range(8)).all() or
            ends[-1]!=routes.shape[1] or (np.diff([0,*ends])<=0).any()):
        raise ValueError("incomplete sentence or band trace")
    out=[];start=0
    for stop in ends:
        rest=routes[:,start+1:stop];positions=rest.shape[1]
        oracle=sum(positions-int(np.bincount(r,minlength=8).max()) for r in rest)
        out.append(dict(positions=positions,first=int((rest!=routes[:,start,None]).sum()),
                        static=int((rest!=fixed[:,None]).sum()),modal=oracle))
        start=stop
    return out
