"""Cold-per-request, two-session-per-layer counts on complete top-2/8 decode traces."""
import numpy as np


def active_decode(ids):
    x=np.asarray(ids)
    if x.ndim!=2 or not x.size or x.dtype.kind not in 'iu' or np.any(x<0) or np.any(x>=32000):
        raise ValueError('expected nonempty rows of Mixtral token IDs')
    return np.logical_and.accumulate(x!=2,axis=1)


def opening_counts(routes):
    """Return two [request,layer,step] arrays. The first step pays two cold opens."""
    q=np.asarray(routes)
    if (q.ndim!=4 or q.shape[-1]!=2 or not q.size or q.dtype.kind not in 'iu'
            or np.any(q<0) or np.any(q>=8) or np.any(q[...,0]==q[...,1])):
        raise ValueError('expected complete top-2/8 routes')
    q=np.sort(q,axis=-1);p,c=q[:,:,:-1],q[:,:,1:]
    guarded=np.full(q.shape[:-1],2,dtype='i1')
    guarded[:,:,1:]-=(p[...,None]==c[...,None,:]).sum(axis=(-1,-2),dtype='i1')
    normal=guarded.copy();normal[:,:,1:]+=p[...,0]==c[...,1]
    return normal,guarded
