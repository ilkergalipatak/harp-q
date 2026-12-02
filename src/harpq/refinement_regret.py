"""CPU witness for the calibration-only Mistral refinement selector."""
import numpy as np

ARMS=('down60-twopass','priv-up','priv-down','priv-both')
QUOTA=(20,60,12,0)


def down_depth(e,first,second):
    e=np.asarray(e,dtype=np.float64)
    if (e.ndim!=2 or e.shape[0]!=3 or not np.isfinite(e).all() or np.any(e<0)
            or not 0<=second<=first<=e.shape[1]):raise ValueError('invalid errors or prefix')
    selected=np.argsort(e[1]-e[0],kind='stable')[:first]
    paid=np.zeros(e.shape[1],dtype=np.uint8);paid[selected]=1
    ids=np.sort(selected)
    paid[ids[np.argsort((e[2]-e[1])[ids],kind='stable')[:second]]]=2
    return paid


def decision(delta):
    return (delta['relative_ppl_pct']<=-1 and delta['upper95_nll']<0 and max(delta['half_ppl_pct'])<0)
