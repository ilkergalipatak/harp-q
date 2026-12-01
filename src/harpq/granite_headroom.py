"""Offline 2-of-8 refinement diagnostics on fixed inputs, never a serving oracle."""
from itertools import combinations
import numpy as np

PAIRS=np.array(list(combinations(range(8),2)),dtype=int)

def bf16_values(words):
    if words.dtype!=np.dtype("<u2"):raise ValueError("wrong bfloat16 storage")
    x=(words.astype("<u4")<<16).view("<f4")
    if not np.isfinite(x).all():raise ValueError("nonfinite bfloat16 capture")
    return x

def counterfactuals(gates,ref,low,high):
    ref,low,high=(np.asarray(t,dtype=np.float64) for t in (ref,low,high))
    gates=np.asarray(gates,dtype=np.float64)
    if not (ref.shape==low.shape==high.shape and ref.ndim==3 and ref.shape[1]==8 and gates.shape==ref.shape[:2]):
        raise ValueError("expected matched token/expert/output tensors")
    low=low-ref;high=high-ref
    benefit=np.sum(low*low-high*high,axis=-1)
    r=np.sum(low*gates[:,:,None],axis=1);d=(high-low)*gates[:,:,None]
    errors=np.stack([np.square(r+d[:,i]+d[:,j]).sum(axis=-1) for i,j in PAIRS],axis=-1)
    if not (np.isfinite(errors).all() and np.isfinite(benefit).all()):raise ValueError("nonfinite mixtures")
    return errors,benefit

def routes(ids):
    ids=np.asarray(ids)
    if (ids.ndim!=3 or ids.shape[-1]!=8 or ids.dtype.kind not in "ui" or ids.min()<0 or ids.max()>=32 or
            np.any(np.diff(np.sort(ids.astype(int),axis=-1),axis=-1)==0)):
        raise ValueError("invalid expert inventory")
    return ids.astype(int)

def fit(ids,gain):
    ids=routes(ids)
    if gain.shape!=ids.shape or not np.isfinite(gain).all():raise ValueError("invalid calibration gains")
    table=[]
    for e,g in zip(ids.transpose(1,0,2),gain.transpose(1,0,2),strict=True):
        counts=np.bincount(e.ravel(),minlength=32)
        total=np.bincount(e.ravel(),weights=g.ravel(),minlength=32)
        table.append(np.divide(total,counts,out=np.full(32,g.mean(),dtype=float),where=counts>0))
    return np.stack(table)

def choose(ids,gates,table,errors):
    ids=routes(ids);gates=np.asarray(gates,dtype=float)
    if (gates.shape!=ids.shape or table.shape!=(ids.shape[1],32) or errors.shape!=(*ids.shape[:2],28)
            or not all(np.isfinite(a).all() for a in (table,gates,errors)) or np.any(gates<0)
            or not np.allclose(gates.sum(axis=-1),1.,atol=.004,rtol=0) or np.any(errors<0)):
        raise ValueError("invalid gates, table or errors")
    importance=table[np.arange(ids.shape[1])[:,None],ids]*gates**2
    # Online proxy uses no oracle information; pair index is in router-slot space.
    selected=np.sort(np.lexsort((ids,-importance),axis=-1)[...,:2],axis=-1)
    proxy=np.all(selected[...,None,:]==PAIRS,axis=-1).argmax(axis=-1)
    a,b=ids[...,PAIRS[:,0]],ids[...,PAIRS[:,1]]
    tie_key=32*np.minimum(a,b)+np.maximum(a,b)
    oracle=np.lexsort((tie_key,errors),axis=-1)[...,0]
    return proxy,oracle

def summarize(scores,proxy_diff,oracle_diff):
    if scores.shape[0]!=8 or scores.shape[-1]!=3 or scores.shape[:-1]!=proxy_diff.shape or proxy_diff.shape!=oracle_diff.shape:
        raise ValueError("incomplete paired windows")
    sums=scores.reshape(8,-1,3).sum(axis=1)
    n,p,o=sums.sum(axis=0);difference=sums[:,1]-sums[:,0]
    gap=float((n-p)/(n-o)) if n>o else None
    wins=int((difference<0).sum())
    return dict(squared_error=dict(native=float(n),proxy=float(p),oracle=float(o)),proxy_minus_native=difference.tolist(),
                proxy_disagrees=float(proxy_diff.mean()),oracle_disagrees=float(oracle_diff.mean()),
                oracle_reduction=float(1-o/n) if n else None,gap_closed=gap,windows_improved=wins,
                passes=bool(n>0 and o<=.90*n and gap is not None and gap>=.25 and wins>=6))

def score_panel(ids,gates,errors,other_table):
    w,t,l,_=ids.shape
    flat=errors.reshape(w*t,l,28)
    proxy,oracle=choose(ids.reshape(w*t,l,8),gates.reshape(w*t,l,8),other_table,flat)
    values=np.stack([flat[...,0],*(np.take_along_axis(flat,i[...,None],axis=-1)[...,0]
                                   for i in (proxy,oracle))],axis=-1)
    return summarize(values.reshape(w,t,l,3),(proxy!=0).reshape(w,t,l),(oracle!=0).reshape(w,t,l))
