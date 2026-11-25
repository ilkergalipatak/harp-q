"""Frozen, window-paired analysis for a short-context Mistral read-budget study."""
import numpy as np

IDS_SHA='f1afecebeff529f1a368cb1622af109b7dcf11bec927f44043d00a08cc9f5f09'


def teacher_span(step):
    if type(step) is not int or not 0<=step<5:raise ValueError('expected one of five teacher steps')
    if step<2:return slice(8*step,8*(step+1))
    return slice(14+step,15+step)


def fresh_starts(length, previous):
    if length!=292994 or len(previous)!=8:
        raise ValueError('unexpected length or number of prior validation windows')
    starts=[(2*i+1)*length//64-32 for i in range(32)]
    if any(not (s+65<=t or t+129<=s) for s in starts for t in previous):
        raise ValueError('new sample overlaps a previous Mistral validation window')
    return starts


def paired_gate(w4, adaptive):
    a,b=(np.asarray(x,dtype=np.float64) for x in (w4,adaptive))
    if any(x.shape!=(32,64) or not np.isfinite(x).all() or x.min()<0 for x in (a,b)):
        raise ValueError('expected two complete 32 by 64 nonnegative NLL arrays')
    delta=b-a; means=delta.mean(axis=1);mu=float(means.mean());wins=int((means<0).sum())
    rng=np.random.Generator(np.random.PCG64(20261125))
    lo,hi=np.quantile(means[rng.integers(0,32,size=(10000,32))].mean(axis=1),[.025,.975])
    return dict(mean_delta=mu,wins=wins,ci95=[float(lo),float(hi)],window_deltas=means.tolist(),
                first8_delta=float(delta[:,:8].mean()),last56_delta=float(delta[:,8:].mean()),
                **{'pass':bool(mu<=-.05 and wins>=24 and hi<0)})
