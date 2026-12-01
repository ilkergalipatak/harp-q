"""Compare one unmodified W6 band and seven W4 bands; no token-route weighting."""
import numpy as np

def screen(rows):
    a=np.asarray(rows,'f8')
    if a.shape!=(6,8,3) or not np.isfinite(a).all() or np.any(a<0):raise ValueError('need 48 band triples')
    low,new,hi=a.transpose(2,0,1)
    old=low.sum(1,keepdims=True)-low+hi;corrected=new.sum(1,keepdims=True)-new+hi
    if min(old.min(),low.sum())<=0:raise ValueError('zero baseline')
    delta=100*(corrected/old-1);pooled=float(100*(corrected.sum()/old.sum()-1))
    improved=int(np.count_nonzero(corrected<old))
    return dict(improved=improved,pooled_pct=pooled,range_pct=[float(delta.min()),float(delta.max())],
                by_layer_pct=(100*(corrected.sum(1)/old.sum(1)-1)).tolist(),
                all_w4_pct=float(100*(new.sum()/low.sum()-1)),advance=improved==48 and pooled<=-5)
