"""Paired equal-layer summary of an unchanged correction's local error."""
import numpy as np


def summarize(rows):
    a=np.asarray(rows,'f8')
    if a.shape!=(32,64,4) or not np.isfinite(a).all():raise ValueError('bad SSE panel')
    e,f,c,d=a.transpose(2,0,1)
    if ((e<=0).any() or (f<0).any() or (c<0).any()
            or not np.allclose(f,e+c-2*d,atol=1e-8,rtol=2e-6)):raise ValueError('inconsistent signed geometry')
    ratio=lambda e,f:f.sum(-1)/e.sum(-1)
    r=ratio(e,f);counts=np.random.default_rng(620522).multinomial(64,np.full(64,1/64),10000)
    draws=((counts@f.T)/(counts@e.T)).mean(1)
    return dict(ratio=float(r.mean()),pooled=float(f.sum()/e.sum()),wins=int((r<1).sum()),
                ci=np.quantile(draws,[.025,.975]).tolist(),layers=r.tolist(),
                halves=[float(ratio(ee,ff).mean()) for ee,ff in zip(np.hsplit(e,2),np.hsplit(f,2),strict=True)])
