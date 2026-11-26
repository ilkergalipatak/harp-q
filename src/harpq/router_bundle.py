"""Whole-expert, fixed-W4 cache model. All decisions use only the current top-k and past."""
from collections import OrderedDict
import numpy as np
from .chunk_codec import plan_chunks


class ExpertSeats:
    """Own concrete slots; return the slot to read/upload for each current expert."""
    def __init__(self,capacity):
        if type(capacity) is not int or capacity<=0:raise ValueError('invalid capacity')
        self.capacity=capacity;self.used=OrderedDict()

    def token(self,ids,protect):
        if (not 0<len(ids)<=self.capacity or len(set(ids))!=len(ids)
                or any(type(i) is not int or i<0 for i in ids) or type(protect) is not bool):
            raise ValueError('invalid token bundle')
        pinned=set(ids) if protect else set();events=[]
        for e in ids:
            miss=e not in self.used
            if not miss:slot=self.used.pop(e)
            elif len(self.used)<self.capacity:slot=len(self.used)
            else:slot=self.used.pop(next(v for v in self.used if v not in pinned))
            self.used[e]=slot;events.append((slot,miss))
        return events


def packet_price(hidden,intermediate):
    """Three routed FFN projections, two complete stages; return wire/index prices, not measurements."""
    chunks=[c for shape in ((intermediate,hidden),(intermediate,hidden),(hidden,intermediate))
            for c in plan_chunks(shape).chunks()]
    return dict(packets=2*len(chunks),logical=2*sum(c.logical_bytes for c in chunks),
                aligned=2*sum(c.physical_bytes for c in chunks))


def count_stream(routes,experts,capacities):
    a=np.asarray(routes)
    if (a.ndim!=2 or a.dtype.kind not in 'iu' or not a.size or len(a)%4 or type(experts) is not int
            or a.min()<0 or a.max()>=experts or (np.diff(np.sort(a,axis=1),axis=1)==0).any()):
        raise ValueError('expected complete, unique, in-range integer routes for one request and layer')
    width=a.shape[1]
    if (not capacities or tuple(sorted(set(capacities)))!=tuple(capacities)
            or any(type(c) is not int or not width<=c<=experts for c in capacities)):
        raise ValueError('capacities must fit a whole route and be strictly increasing')
    caches=[OrderedDict() for _ in capacities]
    serial=[0]*len(caches);protected=serial.copy();adj=[0]*(width+1);union=[0]*(min(experts,4*width)+1)
    prev=None;group=set()
    for j,ids in enumerate(a.tolist()):
        current=set(ids)
        if prev is not None:adj[len(current&prev)]+=1
        prev=current;group.update(ids)
        if j%4==3:union[len(group)]+=1;group.clear()
        for c,(cache,cap) in enumerate(zip(caches,capacities,strict=True)):
            # Snapshot hits before admitting any misses. Both policies end with all
            # selected IDs most recent in router order and identical remaining older IDs.
            protected[c]+=sum(e not in cache for e in ids)
            for e in ids:
                if e in cache:cache.move_to_end(e)
                else:
                    serial[c]+=1
                    if len(cache)==cap:cache.popitem(last=False)
                    cache[e]=None
    return dict(requests=a.size,serial_misses=serial,protected_misses=protected,overlap=adj,union4=union)
