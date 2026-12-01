"""Choose one complete existing code path per group, never four independent winners."""
import numpy as np
from .anchor_packets import decode_stripe


def select_groups(w,old,fit):
    if len(old)!=4 or len(fit)!=4 or w.ndim!=2 or w.shape[0]!=128 or not np.isfinite(w).all():
        raise ValueError('expected two complete group128 stripes')
    cols=w.shape[1]
    def losses(parts):
        rows=[]
        for d in range(1,5):
            err=np.subtract(decode_stripe(parts[:d],cols),w,dtype='f8').reshape(-1,128)
            rows.append(np.einsum('ij,ij->i',err,err))
        return np.stack(rows)
    a,b=losses(old),losses(fit)
    mask=(b<=a).all(axis=0)&(b[1]<a[1])
    def choose(x,y):
        return np.where(mask[:,None],np.frombuffer(y,'u1').reshape(cols,-1),
                        np.frombuffer(x,'u1').reshape(cols,-1)).tobytes()
    head=2*cols
    parts=(choose(old[0][:head],fit[0][:head])+choose(old[0][head:],fit[0][head:]),
           *(choose(x,y) for x,y in zip(old[1:],fit[1:],strict=True)))
    actual=losses(parts)
    if not np.array_equal(actual,np.where(mask,b,a)):raise ValueError('group code path lost in byte splice')
    return parts,mask,np.stack((a.sum(1),b.sum(1),actual.sum(1)))
