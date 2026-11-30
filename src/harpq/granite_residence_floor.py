"""Optimistic file and H2D bounds, not a joint or causal cache policy."""
from collections import defaultdict
from numbers import Integral

import numpy as np

from .granite_rtn_wire import projection_bill
from .granite_selected import _routes


def max_saved(groups, capacity):
    """Maximize unit rewards for repeated keys retained across batch boundaries."""
    if type(capacity) is not int or capacity < 0:
        raise ValueError("invalid capacity")
    last, starts = {}, defaultdict(list)
    for t,keys in enumerate(groups):
        keys=tuple(keys)
        if (not keys or len(set(keys))!=len(keys) or
                any(not isinstance(k,Integral) or isinstance(k,bool) or k<0 for k in keys)):
            raise ValueError("expected a batch of distinct nonnegative keys")
        for k in keys:
            if k in last:
                starts[last[k]].append(t)
            last[k]=t
    if not last:
        raise ValueError("empty trace")
    saved,active=0,[]
    for t in sorted(starts):
        active=[end for end in active if end>t]
        active.extend(starts[t]);saved+=len(starts[t])
        # An interval ending later blocks at least as many subsequent boundaries.
        if len(active)>capacity:
            saved-=len(active)-capacity
            active=sorted(active)[:capacity]
    return saved


def marginal_floor(trace,gpu_slots,ram_slots):
    x=_routes(trace)
    if (x.ndim!=4 or min(x.shape[:3])<1
            or not all(type(c) is int and c>=0 for c in (gpu_slots,ram_slots))
            or gpu_slots+ram_slots>32):
        raise ValueError("invalid request/time/layer panel or slot capacities")
    prefix,wide=(np.sum([projection_bill(p,d) for p in ("input","output")],axis=0)
                 for d in (3,4))
    per_request=[]
    for req in x:
        layers=req.transpose(1,0,2)
        hits=[sum(max_saved(layer,c) for layer in layers) for c in (gpu_slots+ram_slots,gpu_slots)]
        cold=req.size*prefix+(req.size//4)*(wide-prefix)
        file,h2d=map(int,cold-np.asarray(hits)*prefix)
        per_request.append(dict(file=file,h2d=h2d,saved_file_requests=hits[0],saved_h2d_requests=hits[1]))
    return {**{k:sum(r[k] for r in per_request) for k in per_request[0]},"per_request":per_request}
