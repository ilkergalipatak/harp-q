"""Exact balanced partition of the 16 Q4_K digits (offline fitting only)."""
from functools import lru_cache
from itertools import combinations
import numpy as np


def affine_bucket(step, offset):
    s,m = np.asarray(step,dtype="f8"),np.asarray(offset,dtype="f8")
    if (s.shape!=m.shape or not np.isfinite(s).all() or not np.isfinite(m).all()
            or (s<0).any() or (m<0).any()):
        raise ValueError("expected matching nonnegative native affine terms")
    bins = sum((m >= 2*k*s).astype("u1") for k in range(1,8))
    return np.where(s==0,0,bins).astype("u1")


@lru_cache(maxsize=1)
def _tree():
    four = np.array(list(combinations(range(16),4)),dtype="i4")
    eight = np.array(list(combinations(range(16),8)),dtype="i4")
    idx = np.zeros(1<<16,"i4")
    key8 = (1<<eight).sum(1)
    idx[key8] = np.arange(len(eight))
    left8 = np.flatnonzero(eight[:,0]==0)
    right8 = idx[key8[left8]^65535]
    idx[(1<<four).sum(1)] = np.arange(len(four))
    sub = np.array([(0,*p) for p in combinations(range(1,8),3)])
    keys = (1<<eight[:,sub]).sum(2)
    return four, idx[keys], idx[key8[:,None]^keys], left8, right8


def lookup(groups):
    g = np.asarray(groups)
    if g.shape!=(4,4) or g.dtype.kind not in "iu" or not np.array_equal(np.sort(g.ravel()),np.arange(16)):
        raise ValueError("a dictionary must be a permutation of all native digits")
    return g.ravel().argsort().astype("u1")


def solve(hist):
    w = np.asarray(hist,dtype="f8")
    if w.shape!=(16,) or not np.isfinite(w).all() or np.any(w<0):
        raise ValueError("expected 16 finite nonnegative weighted counts")
    four,a,b,left,right = _tree()
    mass = w[four]
    n = mass.sum(1)
    mu = np.divide((mass*four).sum(1),n,out=four.mean(1),where=n>0).astype("<f2")
    cost = (mass*(four-mu[:,None].astype("f8"))**2).sum(1)
    pair = cost[a]+cost[b]
    choice = pair.argmin(1)
    best = pair[np.arange(len(pair)),choice]
    i = (best[left]+best[right]).argmin()
    sets = np.array([left[i],right[i]])
    take = np.sort(np.r_[a[sets,choice[sets]],b[sets,choice[sets]]])
    return four[take].astype("u1"),mu[take]
