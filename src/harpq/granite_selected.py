"""Independent, CPU-replayable policy and selected-only packet accounting."""
import numpy as np
from .anchor_packets import frame_size,length


def _routes(ids):
    x=np.asarray(ids)
    if (x.ndim<2 or x.shape[-1]!=8 or not np.issubdtype(x.dtype,np.integer)
            or x.size==0 or x.min()<0 or x.max()>31 or np.any(np.diff(np.sort(x,axis=-1),axis=-1)==0)):
        raise ValueError("invalid ordered top-eight IDs")
    return x


def counts_from_routes(ids):
    x=_routes(ids)
    if x.ndim!=3:raise ValueError("expected position,layer,rank")
    return np.stack([np.bincount(layer[:,:2].flatten(),minlength=32) for layer in x.transpose(1,0,2)])


def refine(ids,policy,counts):
    x=_routes(ids);c=np.asarray(counts)
    if c.shape!=(32,) or not np.issubdtype(c.dtype,np.integer) or c.min()<0:
        raise ValueError("bad static-priority counts")
    if policy=="dynamic":return x[...,:2]
    if policy=="static":
        order=np.lexsort((x,-c.astype("i8")[x]),axis=-1)
        return np.take_along_axis(x,order[...,:2],axis=-1)
    if policy=="w6":return x[...,:0]
    if policy=="w8":return x
    raise ValueError("unknown selection policy")


def budget(part,depth):
    if depth not in (3,4) or part not in ("input","output"):raise ValueError("bad projection")
    cols=1024 if part=="input" else 512
    return tuple(8*sum(f(cols,s) for s in range(depth)) for f in (frame_size,length))


def replay_choices(routes,applied,policy,counts):
    x=_routes(routes)
    if x.ndim!=3 or applied.shape!=(2,*x.shape[:-1]) or counts.shape!=(x.shape[1],32):
        raise ValueError("bad joint-depth witness")
    chosen=np.stack([refine(x[:,i],policy,c) for i,c in enumerate(counts)],axis=1)
    mask=(x[...,None]==chosen[:,:,None,:]).any(-1)
    bits=(mask*(1<<np.arange(8))).sum(-1)
    if not all(np.array_equal(b,bits) for b in applied):
        raise ValueError("one or both projection depths differ from native-route policy")
    return chosen


def check_io(route,high,rows):
    ids=sorted(map(int,_routes(np.asarray(route)[None])[0]))
    chosen=set(map(int,high))
    if len(high)!=2 or len(chosen)!=2 or not chosen.issubset(ids):raise ValueError("bad high set")
    totals=np.zeros(2,dtype="i8")
    for part,actual in zip(("input","output"),rows,strict=True):
        expected=[]
        for e in ids:
            d=4 if e in chosen else 3
            bill=budget(part,d);totals+=bill
            expected.append([e,d,*bill])
        if actual!=expected:raise ValueError("unexpected expert, depth, or transfer")
    return totals
