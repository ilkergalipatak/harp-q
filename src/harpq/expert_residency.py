"""Exact offline placement under a shared expert-retention budget."""
import numpy as np
from .decode_routes import active_decode, opening_counts

RECENT=-1  # Other codes are 8-bit masks of experts admitted on first use.


def seats(code):
    if type(code) is not int or not RECENT<=code<=255:
        raise ValueError('expected a layer placement code')
    return 2 if code==RECENT else code.bit_count()


def features(routes,ids):
    """Per request/layer: cold-fill repeat counts for each static ID and prior-pair hits."""
    q=np.asarray(routes);active=active_decode(ids);_,opens=opening_counts(q)
    if active.shape!=(q.shape[0],q.shape[2]):raise ValueError('unaligned token IDs')
    static=np.empty((*q.shape[:2],8),dtype='i8')
    for e in range(8):
        uses=(q==e).any(-1)&active[:,None,:]
        static[:,:,e]=uses.sum(2)-uses.any(2)
    return static,((2-opens)*active[:,None,:]).sum(2)


def hits(static,recent,plan):
    s,r=np.asarray(static),np.asarray(recent)
    if s.ndim!=3 or s.shape!=(len(s),len(plan),8) or r.shape!=s.shape[:2]:
        raise ValueError('incompatible placement features')
    for code in plan:seats(code)
    c=np.asarray(plan)
    selected=(c[:,None]&(1<<np.arange(8)))!=0
    return np.where(c==RECENT,r,(s*selected).sum(-1))


def fit(static,recent,budget,mode):
    """Optimize exact seat count; ties prefer fewer moving layers, then smaller code vector."""
    s,r=np.asarray(static),np.asarray(recent)
    if (s.ndim!=2 or s.shape[1]!=8 or not len(s) or r.shape!=(len(s),)
            or any(a.dtype.kind not in 'iu' or (a<0).any() for a in (s,r))
            or type(budget) is not int or not 0<=budget<=8*len(s)
            or mode not in ('static','recent','mixed')):
        raise ValueError('invalid fit inputs')
    # Stored objective is minimized; partial solutions at the same seat count
    # have identical future choices, so deterministic tie-breaking is safe.
    states={0:(0,0,())}
    for l in range(len(s)):
        options=[(0,0,0)]
        if mode!='recent':
            mask=score=0
            for e in sorted(range(8),key=lambda e:(-int(s[l,e]),e)):
                mask|=1<<e;score+=int(s[l,e]);options.append((mask,seats(mask),score))
        if mode!='static':options.append((RECENT,2,int(r[l])))
        after={}
        for used,(neg,moving,path) in states.items():
            for code,cost,gain in options:
                k=used+cost
                if k>budget:continue
                state=(neg-gain,moving+int(code==RECENT),(*path,code))
                if k not in after or state<after[k]:after[k]=state
        states=after
    if budget not in states:raise ValueError('infeasible exact seat count')
    return list(states[budget][2])
