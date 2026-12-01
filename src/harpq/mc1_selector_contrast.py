"""Descriptive, paired within-pack selection contrast on 64 development histories."""
import math
import numpy as np


def development(dynamic,fixed):
    d,f=(np.asarray(x,dtype='f8') for x in (dynamic,fixed))
    if d.shape!=(64,) or f.shape!=d.shape or not np.isfinite([d,f]).all() or min(d.min(),f.min())<0:
        raise ValueError('expected 64 nonnegative paired development NLLs')
    delta=d-f;draws=np.random.default_rng(620472).integers(0,64,(10000,64))
    avg=float(delta.mean());upper=float(np.quantile(delta[draws].mean(1),.95))
    return dict(dynamic_ppl=math.exp(d.mean()),fixed_ppl=math.exp(f.mean()),delta_nll=avg,upper_nll=upper,
                ppl_pct=100*math.expm1(avg),upper_pct=100*math.expm1(upper),
                wins_ties_losses=[int(x.sum()) for x in (delta<0,delta==0,delta>0)])
