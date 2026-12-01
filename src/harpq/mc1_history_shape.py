"""Secondary exact resampling and matched-row diagnostics; never a model admission gate."""
from collections import Counter
from itertools import combinations_with_replacement
from math import expm1, factorial, fsum, isfinite, prod

import numpy as np


def all_draws_upper(blocks):
    """Linear 95th percentile of the n**n equally likely ordered block draws."""
    blocks = tuple(blocks)
    n = len(blocks)
    if not 2 <= n <= 8 or not all(isfinite(v) for v in blocks):
        raise ValueError('expected two to eight finite scalar block means')
    total = n**n
    weighted = []
    for ids in combinations_with_replacement(range(n), n):
        ways = factorial(n) // prod(factorial(k) for k in Counter(ids).values())
        weighted.append((fsum(blocks[i] for i in ids)/n, ways))
    if sum(w for _, w in weighted) != total:
        raise ArithmeticError('incomplete resampling distribution')
    lo, remainder = divmod(95*(total-1), 100)
    seen = 0
    for value, count in sorted(weighted):
        if seen <= lo < seen+count:
            lower = value
        seen += count
        if seen > lo+1:
            return lower+(value-lower)*remainder/100
    raise ArithmeticError('percentile not reached')


def _array(x, shape):
    a = np.asarray(x, dtype='f8')
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'expected finite data of shape {shape}')
    return a


def paired_summary(target_deltas, width=48):
    if width not in (16, 48):
        raise ValueError('only registered target spans are comparable')
    a = _array(target_deltas, (32, width))
    blocks = a.mean(1).reshape(8, 4).mean(1).tolist()
    upper = all_draws_upper(blocks)
    return dict(targets=a.size, block_means=blocks, mean_nll=float(a.mean()),
                relative_ppl_pct=100*expm1(a.mean()), exact_upper_nll=upper,
                exact_upper_ppl_pct=100*expm1(upper))


def shape_terms(dense_h, dense_q, paired_native, harp_shift, q4_shift):
    h, q, n = (_array(x, (32, 48)) for x in (dense_h, dense_q, paired_native))
    hs, qs = (_array(x, (32,)) for x in (harp_shift, q4_shift))
    residual = (n-(h-q)).mean(1) - (hs-qs)
    if np.abs(residual).max() > 1e-12:
        raise ValueError('per-row execution-shape identity failed')
    return dict(native_minus_q4=float(n.mean()), dense_minus_q4=float((h-q).mean()),
                harp_streamed_minus_dense=float(hs.mean()), q4_incremental_minus_dense=float(qs.mean()),
                max_row_closure_nats=float(np.abs(residual).max()))


def history_suffix(row, index, dense_h, dense_q):
    d = _array(row['position_deltas'], (64,))[16:]
    h, q = (_array(x, (48,)) for x in (dense_h, dense_q))
    v = row['spans']['decode']
    h_shift = v['nll_h'] - h.mean()
    q_shift = v['nll_q'] - q.mean()
    actual = [d.mean(), v['nll_h']-v['nll_q'], h_shift, q_shift]
    expected = [v['delta'], v['delta'], v['harp_vs_dense_mean'], v['q4_vs_dense_mean']]
    if (row['row'] != index or v['targets'] != 48 or
            not np.allclose(actual, expected, rtol=0, atol=1e-12)):
        raise ValueError('suffix targets, dense references or native source means disagree')
    return d, h_shift, q_shift
