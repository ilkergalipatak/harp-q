"""Descriptive paired development-panel PPL, preserving histories in the bootstrap."""
import numpy as np


def quality_pair(candidate,baseline):
    a,b=(np.asarray(v,dtype=np.float64) for v in (candidate,baseline))
    if a.shape!=(8,9) or b.shape!=a.shape or not all(np.isfinite(v).all() and v.min()>=0 for v in (a,b)):
        raise ValueError("expected 8 paired histories of 9 finite observed-token NLLs")
    delta=(a-b).mean(axis=1)
    sampled=delta[np.random.default_rng(20261203).integers(0,8,(10000,8))].mean(axis=1)
    return dict(harp_ppl=float(np.exp(a.mean())),q4_ppl=float(np.exp(b.mean())),
                ppl_pct=float(100*np.expm1(delta.mean())),mean_delta_nats=float(delta.mean()),
                ci95_pct=(100*np.expm1(np.quantile(sampled,[.025,.975]))).tolist())
