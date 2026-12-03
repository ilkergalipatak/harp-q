import numpy as np


def spans():
    return ((0,18,False),(18,22,True),(22,24,False))


def table(arm, plan):
    if arm=="prior":
        return np.broadcast_to(np.arange(32)[:,None]%2==1,(32,14)).copy()
    if arm not in ("split","dual"): raise ValueError("unknown arm")
    ids=plan[arm]["group_ids"]
    if ids!=sorted(set(ids)) or not all(type(i) is int and 0<=i<448 for i in ids):
        raise ValueError("invalid frozen allocation")
    out=np.zeros(448,bool);out[ids]=True
    return out.reshape(32,14)


def pair_effect(a,b):
    if a.shape!=b.shape or a.shape!=(64,9) or not np.isfinite([a,b]).all():
        raise ValueError("expected 576 paired losses")
    d=(a-b).mean(1);ix=np.random.default_rng(620741).integers(64,size=(10000,64))
    return (100*np.expm1([d.mean(),np.quantile(d[ix].mean(1),.95),d[:32].mean(),d[32:].mean()])).tolist()
