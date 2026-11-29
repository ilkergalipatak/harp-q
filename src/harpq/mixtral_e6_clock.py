"""Predeclared crossover and paired latency summary for the existing 24 x 32 panel."""
import numpy as np

_FIRST=(('trace33','fixed'),('trace33','swap'),('trace32','swap'),('trace32','fixed'))
ORDER=(_FIRST,tuple(reversed(_FIRST)))


def paired(fixed,swap):
    x,y=(np.asarray(z) for z in (fixed,swap))
    if any(z.shape!=(2,24,32) or z.dtype.kind not in 'iu' or (z<=0).any() for z in (x,y)):
        raise ValueError('expected two complete paired 24-window decode repetitions in ns')
    x,y=x/1e6,y/1e6
    delta=y-x
    bywindow=delta.mean(axis=(0,2))
    draws=np.random.default_rng(620294).integers(24,size=(10000,24))
    ci=np.quantile(bywindow[draws].mean(axis=1),[.025,.975]).tolist()
    def stats(v):
        return dict(mean_ms=float(v.mean()),p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),
                    per_repeat_ms=v.mean(axis=(1,2)).tolist())
    return dict(fixed=stats(x),swap=stats(y),speedup=float(x.mean()/y.mean()),
                reduction_pct=float(100*(1-y.mean()/x.mean())),paired_ci_ms=ci,
                faster=bool(ci[1]<0 and (delta.mean(axis=(1,2))<0).all()))
