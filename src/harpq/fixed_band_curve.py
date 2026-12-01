"""Trace-only band cache. No storage, timing, or kernel measurements."""
from collections import OrderedDict
import numpy as np


def band_curve(requests,capacities,universe,*,prompt=None):
    q=np.asarray(requests)
    if q.ndim!=3 or not q.size or q.dtype.kind not in 'iu' or q.min()<0 or q.max()>=universe:
        raise ValueError('invalid physical band requests')
    t,l,k=q.shape;s=np.sort(q.astype('i8'),axis=-1)
    if np.any(np.diff(s,axis=-1)==0) or not capacities or any(type(c)!=int or c<k for c in capacities):
        raise ValueError('duplicate IDs or insufficient slots')
    named=(s+np.arange(l)[None,:,None]*universe).tolist()
    if prompt is not None and not (type(prompt)==int and 0<=prompt<=t):raise ValueError('invalid prompt')
    head=t if prompt is None else prompt
    seq=[named[i][j] for j in range(l) for i in range(head)]
    seq.extend(named[i][j] for i in range(head,t) for j in range(l))
    out=[]
    for cap in capacities:
        live=OrderedDict();miss=0
        for ids in seq:
            for b in ids:
                if b in live:del live[b]  # protect every requested hit before eviction
                else:miss+=1
            while len(live)+k>cap:live.popitem(last=False)
            live.update(dict.fromkeys(ids))  # equal-age eviction uses ascending ID
        out.append(miss)
    return out
