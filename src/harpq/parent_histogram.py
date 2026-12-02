"""Offline low-digit prediction from parent-only high-digit context."""
import numpy as np

THRESHOLDS = (1,2,4,6,9,13,20)


def cell_ids(high):
    h = np.asarray(high)
    if h.ndim < 2 or h.shape[-1] != 32 or h.dtype.kind not in "iu" or np.any((h < 0)|(h > 3)):
        raise ValueError("expected subgroups of 32 two-bit high digits")
    counts = np.stack([(h==i).sum(-1,dtype=np.uint8) for i in range(4)],axis=-1)
    count_bin = np.searchsorted(THRESHOLDS,counts).astype("u1")
    total = h.sum(-1,keepdims=True,dtype=np.uint8)
    band = (total>=44).astype("u1")+(total>=53)
    return (h*24 + 3*np.take_along_axis(count_bin,h.astype(np.intp),axis=-1) + band).astype("u1")


def fit(hist):
    """Fit rounded centers from scale²-weighted counts (..., high, count, sum, low)."""
    h = np.asarray(hist,dtype="f8")
    if h.shape[-4:] != (4,8,3,4) or not np.isfinite(h).all() or (h<0).any():
        raise ValueError("expected finite nonnegative low-digit moments")
    n = h.sum(-1)
    low = h @ np.arange(4.)
    total = n.sum(axis=(-2,-1))
    plain = np.divide(low.sum(axis=(-2,-1)),total,out=np.full(total.shape,1.5),where=total>0)
    c = np.divide(low,n,out=np.broadcast_to(plain[...,None,None],n.shape).copy(),where=n>0)
    return c.astype("<f2"),plain.astype("<f2")


def errors(hist,center):
    h,c = np.asarray(hist,dtype="f8"),np.asarray(center,dtype="f8")
    if (h.shape[-4:] != (4,8,3,4) or not np.isfinite(h).all() or (h<0).any() or
            not np.isfinite(c).all() or ((c<0)|(c>3)).any()):
        raise ValueError("invalid moments or center")
    return (h*(np.arange(4.)-c[...,None])**2).sum(axis=(-4,-3,-2,-1))
