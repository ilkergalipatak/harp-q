"""Independent CPU reconstruction and paired effects for the frozen-MoE diagnostic."""
import numpy as np


def combine(residual, experts, ids, rank_weights):
    """Replace expert IDs without implicitly changing their rank-wise mixing weights."""
    r = np.asarray(residual, dtype=np.float32)
    w = np.asarray(rank_weights, dtype=np.float32)
    if (r.ndim != 1 or len(ids) != 2 or len(set(ids)) != 2 or w.shape != (2,) or
            not np.isfinite(r).all() or not np.isfinite(w).all() or
            (w < 0).any() or not np.isclose(w.sum(), 1., rtol=0, atol=2e-7)):
        raise ValueError('invalid residual, top-2 or rank weights')
    moe = np.zeros_like(r)
    for i, weight in sorted(zip(ids, w)):
        x = np.asarray(experts[i], dtype=r.dtype)
        if x.shape != r.shape or not np.isfinite(x).all():
            raise ValueError('invalid expert vector')
        moe += x * weight
    return r + moe


def factorial(reference, cells):
    ref = np.asarray(reference, dtype=np.float64)
    scale = np.linalg.norm(ref)
    if (ref.ndim != 1 or not np.isfinite(scale) or not scale or
            set(cells) != {'baseline', 'ids', 'weights', 'both'}):
        raise ValueError('need one nonzero finite reference and four paired cells')
    errors = {}
    for k, v in cells.items():
        a = np.asarray(v, dtype=np.float64)
        if a.shape != ref.shape or not np.isfinite(a).all():
            raise ValueError('invalid cell vector')
        errors[k] = float(np.linalg.norm(a - ref) / scale)
    reductions = {k: errors['baseline'] - errors[k] for k in ('ids', 'weights', 'both')}
    return dict(rel_l2=errors, error_reduction=reductions,
                interaction=reductions['ids'] + reductions['weights'] - reductions['both'])
