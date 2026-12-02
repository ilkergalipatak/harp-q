"""Geometry-only gate for a fixed rank-eight unpaid up correction (not a PPL metric)."""
import numpy as np
from .v4_prefix import HEAD


def factor_bill():
    body=36*4096;slack=(-(HEAD.size+body))%4096
    return dict(useful_per_layer=(4096+14336)*8*2,max_per_stripe=(128+64)*8*2,
                slack_per_stripe=slack)


def summarize(errors):
    a=np.asarray(errors,'f8')
    if a.shape!=(32,32,2) or not np.isfinite(a).all() or a.min()<0:raise ValueError('expected layer/window/SSE pair')
    def ratios(sl):
        pair=a[:,sl,:].sum(1)
        if np.any(pair[:,0]<=0):raise ValueError('empty unpaid error norm')
        return pair[:,1]/pair[:,0]
    h=ratios(slice(16,32));halves=[float(ratios(sl).mean()) for sl in (slice(16,24),slice(24,32))]
    return dict(train=float(ratios(slice(16)).mean()),held=float(h.mean()),halves=halves,
                layers_better=int((h<1).sum()),by_layer=h.tolist(),
                advance=bool(max(halves)<=.9 and h.mean()<=.9 and (h<1).sum()>=24))
