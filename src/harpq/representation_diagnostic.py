"""Private C2 numerical experiment. Never a v2/native representation.

The isolated parameterized solver deliberately preserves calibration.py's arithmetic
and acceptance order; differential A05 tests guard that duplication. No public default
or production codebook is changed. See docs/SPEC_REPRESENTATION_DIAGNOSTIC.md.
"""
import numpy as np


def nearest(values, scales, grid):
    normalized = np.divide(values, scales[:, None], out=np.zeros_like(values),
                           where=scales[:, None] > 0)
    if grid == 'A':
        return np.clip(np.rint(normalized), -2, 1)
    if grid == 'S':
        return np.clip(np.rint(normalized+1.5), 0, 3)-1.5
    raise ValueError('unknown diagnostic grid')


def assign_pair(values, scale1, scale2, grid, base_weight):
    """Internal validated-array helper; exact conditional 16-pair search."""
    best = np.full(values.shape, np.inf)
    first, second = np.zeros_like(values), np.zeros_like(values)
    for code1 in np.arange(4) - (2 if grid == 'A' else 1.5):
        error1 = values-scale1[:, None]*code1
        code2 = nearest(error1, scale2, grid)
        error2 = error1-scale2[:, None]*code2
        cost = base_weight*error1**2 + error2**2
        better = cost < best
        best[better], first[better], second[better] = cost[better], code1, code2[better]
    return first, second


def objective(w, d, q1, q2, s1, s2, base_weight):
    e1 = w-q1*s1[:, None]
    e2 = e1-q2*s2[:, None]
    loss2 = np.sum(d*e2**2, axis=1)
    return base_weight*np.sum(d*e1**2, axis=1)+loss2, loss2


def fit_scales(w, d, q1, q2, base_weight):
    """Nonnegative 2-variable solve, rounded to the actual stored FP16 scales."""
    a = (1+base_weight)*np.sum(d*q1.astype(np.float64)**2, axis=1)
    b = np.sum(d*q1*q2, axis=1)
    c = np.sum(d*q2.astype(np.float64)**2, axis=1)
    u = (1+base_weight)*np.sum(d*w*q1, axis=1)
    v = np.sum(d*w*q2, axis=1)
    det = a*c-b*b
    valid = det > np.finfo(np.float64).eps*np.maximum(a*c, 1e-300)
    s1 = np.divide(c*u-b*v, det, out=np.zeros_like(u), where=valid)
    s2 = np.divide(a*v-b*u, det, out=np.zeros_like(v), where=valid)
    candidates = [(np.zeros_like(u), np.zeros_like(v)),
        (np.maximum(np.divide(u,a,out=np.zeros_like(u),where=a>0),0), np.zeros_like(v)),
        (np.zeros_like(u), np.maximum(np.divide(v,c,out=np.zeros_like(v),where=c>0),0)),
        (s1, s2)]
    best = np.full(len(w), np.inf)
    result1, result2 = np.zeros_like(u), np.zeros_like(v)
    for x,y in candidates:
        cost = a*x*x+2*b*x*y+c*y*y-2*u*x-2*v*y
        use = (x>=0) & (y>=0) & np.isfinite(cost) & (cost<best)
        best[use], result1[use], result2[use] = cost[use], x[use], y[use]
    if np.any(result1 > 65504) or np.any(result2 > 65504):
        raise OverflowError('diagnostic scales exceed FP16')
    return result1.astype(np.float16).astype(np.float64), result2.astype(np.float16).astype(np.float64)
