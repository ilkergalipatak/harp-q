"""Attainable bounds, not imputed identities, for partially observed Mixtral top-2 routes."""
from itertools import combinations
import numpy as np

PAIRS=np.array(list(combinations(range(8),2)))
MASKS=((1<<PAIRS[:,0])|(1<<PAIRS[:,1])).astype('u1')


def allowed_pairs(seen,watched):
    x=np.asarray(seen)
    if (x.ndim!=2 or not x.size or x.dtype!=np.uint8 or type(watched) is not int
            or not 0<=watched<=255 or np.any(x & (255-watched))):
        raise ValueError('invalid observed mask')
    choices=(MASKS & watched)==x[...,None]
    if not np.all(choices.any(-1)):raise ValueError('observation incompatible with two experts')
    return choices


def path_bounds(choices):
    """Min/max number of preventable opens per stream, independent across streams only."""
    a=np.asarray(choices)
    if (a.dtype!=bool or a.ndim!=3 or a.shape[-1]!=28 or not a.size
            or a.shape[1]>16000 or not a.any(-1).all()):
        raise ValueError('invalid allowed route states')
    big=30000
    lo=np.where(a[:,0],0,big).astype('i2');hi=np.where(a[:,0],0,-big).astype('i2')
    for t in range(1,a.shape[1]):
        # Costs depend only on the smaller ID of the previous pair and larger ID of the next.
        l=np.empty((len(a),8),dtype='i2');h=np.empty_like(l)
        for m in range(1,8):
            hit=PAIRS[:,0]==m
            l[:,m]=lo[:,~hit].min(1);h[:,m]=hi[:,~hit].max(1)
            if hit.any():
                l[:,m]=np.minimum(l[:,m],1+lo[:,hit].min(1))
                h[:,m]=np.maximum(h[:,m],1+hi[:,hit].max(1))
        lo=np.where(a[:,t],l[:,PAIRS[:,1]],big);hi=np.where(a[:,t],h[:,PAIRS[:,1]],-big)
    return lo.min(1),hi.max(1)
