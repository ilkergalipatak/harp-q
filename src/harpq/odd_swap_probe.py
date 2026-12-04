"""One intervention = one paid/unpaid exchange at one position in one odd layer."""
import numpy as np

SSE_EPS, NLL_EPS = 1e-8, 1e-4


def roster(fixed, price):
    if (fixed.ndim!=2 or fixed.dtype!=bool or fixed.shape!=price.shape
            or not np.isfinite(price).all() or (price<=0).any()):
        raise ValueError("invalid policy or tariff")
    rows=[]
    for i in range(1,len(fixed),2):
        if np.any(price[i]!=price[i,0]):
            raise ValueError("not a common odd-layer tariff")
        rows.extend((i,int(d),int(r)) for d in np.flatnonzero(fixed[i])
                    for r in np.flatnonzero(~fixed[i]))
    return rows


def prefix_and_self(n):
    p=np.arange(n)
    return np.concatenate((p[None,:]<p[:,None],np.eye(n,dtype=bool)),axis=1)


def summarize(cases, delta_sse, delta_nll):
    if (delta_sse.ndim!=3 or delta_sse.shape!=delta_nll.shape or len(cases)!=len(delta_sse)
            or not np.isfinite(delta_sse).all() or not np.isfinite(delta_nll).all()):
        raise ValueError("expected paired case x target-position x history grids")
    rows=[]
    for (i,d,r),s,n in zip(cases,delta_sse,delta_nll,strict=True):
        better=s < -SSE_EPS
        harm=better & (n>NLL_EPS)
        rows.append(dict(layer=i,donor=d,receiver=r,mean_sse=float(s.mean()),mean_nll=float(n.mean()),
            opposite_mean=bool(s.mean() < -SSE_EPS and n.mean()>NLL_EPS),
            local_better=int(better.sum()),opposite=int(harm.sum()),
            nll_tie_given_better=int((better & (abs(n)<=NLL_EPS)).sum()),
            opposite_histories=int(harm.any(0).sum()),nll_worse_histories=int((n.mean(0)>NLL_EPS).sum()),
            nll_when_local_better=float(n[better].mean()) if better.any() else None))
    return rows
