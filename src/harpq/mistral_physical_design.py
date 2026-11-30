"""Finite-panel systematic-offset planning; never a physical quality observation."""
import math
import numpy as np


def design_cell(delta,n):
    d=np.asarray(delta,dtype='f8')
    if type(n)!=int or n not in (64,128,256,512) or d.shape!=(512,) or not np.isfinite(d).all():
        raise ValueError('expected complete locked panel and registered physical sample size')
    stride=512//n
    subsets=d.reshape(n,stride).T
    uppers=[]
    for width in (2,n//32):
        blocks=n//width
        draw=np.random.default_rng(620300).integers(0,blocks,size=(10000,blocks))
        uppers.append(np.array([np.quantile(row.reshape(blocks,width).mean(1)[draw].mean(1),.95)
                                for row in subsets]))
    worst=np.maximum(*uppers)
    def limits(values):return [100*math.expm1(float(f(values))) for f in (np.min,np.max)]
    grand=float(subsets.mean(axis=1).mean())
    if not math.isclose(grand,float(d.mean()),abs_tol=1e-14):raise ValueError('offsets lost observations')
    return dict(windows=n,offsets=stride,failing_offsets=int((worst>math.log1p(.01)).sum()),
                paired_upper_pct_range=limits(uppers[0]),stratum_upper_pct_range=limits(uppers[1]),
                worst_upper_pct_range=limits(worst),point_pct_range=limits(subsets.mean(axis=1)),
                grand_mean_nll=grand)
