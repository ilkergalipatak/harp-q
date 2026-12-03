"""Causal prefix/suffix interventions at a single frozen Mistral allocation."""
import numpy as np


def spans(arm):
    if arm not in {"hhh","hhl","lhh","lhl"}:raise ValueError("unknown intervention")
    return ((0,18,arm[0]=="h"),(18,22,True),(22,24,arm[2]=="h"))


def decompose(rows):
    if set(rows)!={"hhh","lhh","hhl","lhl","external"}:raise ValueError("incomplete cross")
    if any(x.shape!=(64,9) or not np.isfinite(x).all() for x in rows.values()):raise ValueError("bad loss panel")
    h,a,b,f,q=(rows[k] for k in ("hhh","lhh","hhl","lhl","external"))
    if not np.array_equal(h[:,:7],b[:,:7]) or not np.array_equal(a[:,:7],f[:,:7]):
        raise ValueError("future switch changed earlier scores")
    return {k:x.mean(1) for k,x in (("hybrid_minus_external",h-q),("early",a-h),
                                    ("late",b-h),("interaction",(f-a)-(b-h)))}
