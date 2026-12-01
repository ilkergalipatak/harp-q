"""Eight registered systems prompts; the qualification workers never time a candidate."""
from collections import Counter
import numpy as np
from .micro_teacher import SENTINELS
from .physical_cohort import panel


def prompts(wiki,play):
    panels={'wiki':wiki,'play':play}
    if any(a.shape!=(512,65) or a.dtype!=np.int64 or a.min()<0 or a.max()>=32000 for a in panels.values()):
        raise ValueError('need both complete token panels')
    counts=Counter(tuple(x[:16]) for a in panels.values() for x in a)
    out={(k,i):a[i,:16].tolist() for k,a in panels.items() for i in SENTINELS}
    if any(counts[tuple(ids)]!=1 for ids in out.values()):
        raise ValueError('duplicate registered systems prompt; never redraw')
    return out


def eligible(records):
    schedule=cases()
    if set(records)!={t for t,*_ in schedule}:raise ValueError('qualification is incomplete')
    rows={(key,row,g,arm):records[t] for t,g,row,key,arm,role in schedule if role=='physical'}
    return [[g,key,row] for row in SENTINELS for key in ('wiki','play') for g in (2,4)
            if all(rows[key,row,g,arm]['passed'] and rows[key,row,2,arm]['bits']==rows[key,row,4,arm]['bits']
                   for arm in ('fixed-retain','dynamic-retain'))]


def files(wiki,play):
    return prompts(panel(wiki,'wiki'),panel(play,'play'))


def cases():
    return [(f'g{g}-q{row:03}-{arm}-{role}-{key}',g,row,key,arm,role)
            for row in SENTINELS for key in ('wiki','play') for arm in ('fixed-retain','dynamic-retain')
            for g,role in ((4,'oracle'),(2,'physical'),(4,'physical'))]


def expected_traffic(pages,all_miss):
    """Price one bundle from ranks, before looking at the worker's queue counters."""
    p=np.sort(np.asarray(pages),axis=-1)
    if (p.ndim!=3 or p.shape[1:]!=(32,472) or not 16<=len(p)<=19 or p.dtype.kind not in 'iu'
            or p.min()<0 or p.max()>=3584 or (np.diff(p,axis=-1)==0).any() or len(all_miss)!=len(p)-15):
        raise ValueError('incomplete four-token request or all-miss baseline')
    hit=np.zeros(p.shape[:2],dtype=bool)
    hit[1:16]=np.all(p[1:16]==p[:15],axis=-1)  # adjacent positions only within the same layer prefill
    ext=1+np.count_nonzero(np.diff(p,axis=-1)!=1,axis=-1)
    out=[]
    for j,base in enumerate(all_miss):
        sl=slice(0,16) if j==0 else slice(15+j,16+j)
        h=hit[sl];n=int(h.sum());saved=n*472*4096
        if len(base)!=2 or any(type(b)!=int or b<saved for b in base):raise ValueError('invalid byte baseline')
        out.append(dict(misses=h.size-n,hits=n,read_requests=int(ext[sl][~h].sum()),file_h2d=[b-saved for b in base]))
    return out
