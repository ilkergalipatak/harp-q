"""Frozen endpoints for the bounded packed Mistral page experiment."""
import numpy as np

K=472
BUDGETS={"zero":(0,0),"small":(512,384),"large":(2048,768)}
CELLS=(("zero","sparse"),("small","sparse"),("small","scan"),("small","static"),
       ("large","static"),("large","scan"),("large","sparse"))

def limits(budget,mode):
    if budget not in BUDGETS or mode not in ("sparse","scan","static") or (budget=="zero" and mode!="sparse"):
        raise ValueError("unpriced mode")
    g,r=BUDGETS[budget]
    return (g<<20)-(32*K*4096 if mode=="static" else 0),r<<20

def page_equivalence(x,y):
    a,b=(np.asarray(v) for v in (x,y))
    if (a.ndim!=1 or not len(a) or a.shape!=b.shape or any(v.dtype.kind not in "ui" or
        v.min()<0 or v.max()>=3584 or len(np.unique(v))!=len(v) for v in (a,b))):
        raise ValueError("invalid choices")
    return np.array_equal(np.sort(a),np.sort(b)),np.array_equal(a,b)

def clock_summary(ns):
    a=np.asarray(ns)
    if a.shape!=(2,12) or a.dtype.kind not in "ui" or (a<0).any():raise ValueError("wrong clock panel")
    warm=a[:,4:]/1e6
    return dict(n=warm.size,mean_ms=float(warm.mean()),p50_ms=float(np.median(warm)),
                p95_ms=float(np.quantile(warm,.95)),first_ms=float(a[:,0].mean()/1e6))

def prior_step_hits(choices):
    """Pages reusable if precisely one preceding selection per layer is retained."""
    a=np.asarray(choices)
    if a.ndim!=3 or min(a.shape)<1:raise ValueError("expected step/layer/page")
    hits=[];prev=[set() for _ in range(a.shape[1])]
    for token in a:
        count=0
        for layer,ids in enumerate(token):
            page_equivalence(ids,ids)
            now=set(map(int,ids))
            count+=len(now & prev[layer]);prev[layer]=now
        hits.append(count)
    return hits

def extent_floor(ids):
    """Fewest disjoint contiguous reads that can cover all pages at <=1.2x.

    Each bridged gap buys exactly one fewer extent, so spend the per-layer
    spare-page budget on the shortest gaps first. No device latency model.
    """
    page_equivalence(ids,ids)
    gaps=np.diff(np.sort(np.asarray(ids,dtype=np.int64)))-1
    costs=np.sort(gaps[gaps>0]).cumsum()
    joins=int(np.searchsorted(costs,len(ids)//5,side="right"))
    return 1+len(costs),1+len(costs)-joins,len(ids)+(int(costs[joins-1]) if joins else 0)
