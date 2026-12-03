"""Descriptive sensitivity to the four process blocks, not independent token samples."""
from itertools import product
import numpy as np


def summarize(candidate,baseline):
    rows=range(40,48)
    if set(candidate)!=set(rows) or set(baseline)!=set(rows):raise ValueError('not the paired timing panel')
    a,b=(np.array([v[r] for r in rows],dtype='f8').reshape(4,2) for v in (candidate,baseline))
    if not all(np.isfinite(v).all() and (v>0).all() for v in (a,b)):raise ValueError('bad request time')
    def ratio(ix):return 100*(np.median(a[ix],axis=(-2,-1))/np.median(b[ix],axis=(-2,-1))-1)
    draws=np.array(list(product(range(4),repeat=4)))
    omit=np.array([[i for i in range(4) if i!=k] for k in range(4)])
    return dict(draws=len(draws),omitted_pct=ratio(omit).tolist(),
                interval_pct=np.quantile(ratio(draws),[.025,.975]).tolist())
