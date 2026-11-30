"""Independent preparation and verification of the native Granite layer boundary."""
import re
import numpy as np
from .granite_progressive import name_for
from .granite_rtn_wire import frame_size


def check_routing_controls(ids):
    # Independent PyTorch CUDA topk(8) on a constant row and arange(32)%3.
    if not np.array_equal(ids,[[7,6,4,5,1,0,2,3],[23,20,14,17,5,2,8,11]]):
        raise ValueError("incorrect tie handling")


def check_routing(expected, actual):
    x,y=map(np.asarray,(expected,actual))
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=8:raise ValueError("bad routing shape")
    for r in (x,y):
        if not np.issubdtype(r.dtype,np.integer) or r.min()<0 or r.max()>31 or np.any(np.diff(np.sort(r),axis=1)==0):
            raise ValueError("invalid router indices")
    return (np.sort(x[:,:2])==np.sort(y[:,:2])).all(1)&(np.sort(x)==np.sort(y)).all(1)


def inventory_lines(m):
    if len(m)!=1536:raise ValueError("incomplete inventory")
    for l in range(24):
        for e in range(32):
            for p,c in (("input",1024),("output",512)):
                n=name_for(l,e,p);r=m[n]
                if (r["shape"]!=[1024,c] or r["size"]!=[8*frame_size(c,i) for i in range(4)]
                        or len(r["sha"])!=4 or not all(re.fullmatch("[0-9a-f]{64}",v) for v in r["sha"])):
                    raise ValueError("bad matrix")
                yield " ".join((n,*r["sha"]))
