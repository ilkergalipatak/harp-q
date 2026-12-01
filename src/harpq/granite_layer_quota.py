"""Offline exact allocation of a fixed number of same-size nested expert suffixes."""
import numpy as np

def curves(gates,ref,low,high):
    ref,low,high=(np.asarray(v,dtype=np.float64) for v in (ref,low,high))
    g=np.asarray(gates,dtype=np.float64)
    if ref.ndim!=3 or low.shape!=ref.shape or high.shape!=ref.shape or g.shape!=ref.shape[:2] or g.shape[1]!=8:
        raise ValueError("mismatched counterfactuals")
    e=np.sum((low-ref)*g[:,:,None],axis=1);delta=(high-low)*g[:,:,None]
    out=[(e*e).sum(axis=-1)]
    for j in range(8):
        e=e+delta[:,j];out.append((e*e).sum(axis=-1))
    v=np.stack(out,axis=-1)
    if not np.isfinite(v).all():raise ValueError("nonfinite curve")
    return v

def allocate(cost,budget):
    cost=np.asarray(cost,dtype=float)
    if cost.ndim!=3 or not np.isfinite(cost).all() or type(budget)!=int:
        raise ValueError("invalid cost table or budget")
    n,layers,width=cost.shape
    if n==0 or layers==0 or width==0 or not 0<=budget<=layers*(width-1):raise ValueError("infeasible budget")
    best=np.full((n,budget+1),np.inf);best[:,0]=0.
    take=np.zeros((layers,n,budget+1),dtype=int)
    for l in reversed(range(layers)):
        nxt=np.full_like(best,np.inf)
        for q in range(min(width,budget+1)):
            candidate=best[:,:budget+1-q]+cost[:,l,q,None]
            improves=candidate<nxt[:,q:]
            np.copyto(nxt[:,q:],candidate,where=improves)
            np.copyto(take[l,:,q:],q,where=improves)
        best=nxt
    remain=np.full(n,budget);rows=np.arange(n);chosen=[]
    for step in take:
        q=step[rows,remain];chosen.append(q);remain-=q
    if remain.any():raise ValueError("allocator failed exact quota")
    return np.stack(chosen,axis=1)

def evaluate(curve,fixed):
    from .granite_headroom import summarize
    if curve.shape!=(8,64,24,9) or fixed.shape!=(24,) or fixed.sum()!=48:
        raise ValueError("unexpected Granite cohort")
    flat=curve.reshape(512,24,9);oracle=allocate(flat,48)
    def pick(q):return flat[np.arange(512)[:,None],np.arange(24),q].sum(axis=-1)
    n,p,o=pick(2),pick(fixed),pick(oracle);totals=flat[:,:,2].sum(axis=0)
    score=summarize(np.stack((n,p,o),-1).reshape(8,64,3),
                    np.full((8,64),np.any(fixed!=2)),(oracle!=2).any(axis=-1).reshape(8,64))
    return dict(**score,quota=fixed.tolist(),all_w6=float(pick(0).sum()),all_w8=float(pick(8).sum()),
                largest_native_layer=int(totals.argmax()),largest_native_fraction=float(totals.max()/totals.sum()))
