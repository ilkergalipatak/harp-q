"""Calibration-only W6/W8 noninferiority gates for the unchanged, repaired Mistral family."""
import numpy as np


def suffix_gate(w4,old6,old8,new6,new8):
    w4,old6,old8,new6,new8=(np.asarray(x,dtype='f8') for x in (w4,old6,old8,new6,new8))
    if any(a.shape!=(32,64) or not np.isfinite(a).all() or a.min()<0 for a in (w4,old6,old8,new6,new8)):
        raise ValueError('expected all calibration target losses')
    draw=np.random.Generator(np.random.PCG64(20261125)).integers(0,32,(10000,32))
    result={}
    for name,a,b in [('w6',old6,new6),('w8',old8,new8)]:
        delta=(b-a).mean(axis=1)
        result[name]=dict(mean=float(delta.mean()),ci95=np.quantile(delta[draw].mean(1),[.025,.975]).tolist())
    result['monotone_mean']=bool(new8.mean()<=new6.mean()<=w4.mean())
    result['pass']=result['monotone_mean'] and all(result[k]['ci95'][1]<=.05 for k in ('w6','w8'))
    return result
