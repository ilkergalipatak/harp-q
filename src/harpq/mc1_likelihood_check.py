"""Independent arithmetic witness for the frozen MC1 matched-history endpoint."""
import math

import numpy as np


def shifted_nll(logits, history):
    """Compute log(sum_i exp(logit_i - logit_next_id)) in a balanced log tree."""
    x, ids = np.asarray(logits), np.asarray(history)
    if (x.ndim != 2 or x.dtype != np.float32 or min(x.shape) < 1
            or ids.shape != (len(x) + 1,) or ids.dtype.kind not in 'iu'
            or ids.min() < 0 or ids.max() >= x.shape[1] or not np.isfinite(x).all()):
        raise ValueError('invalid model logits or next-token history')
    mass = x.astype(np.float64)
    mass -= mass[np.arange(len(x)), ids[1:]][:, None]
    while mass.shape[1] > 1:
        n = mass.shape[1] // 2
        pairs = np.logaddexp(mass[:, :2*n:2], mass[:, 1:2*n:2])
        mass = np.column_stack((pairs, mass[:, -1])) if mass.shape[1] % 2 else pairs
    return mass[:, 0]


def check_losses(h, q, row):
    ref = np.asarray(row['position_deltas'], dtype=np.float64)
    if any(v.shape != (64,) or not np.isfinite(v).all() for v in (h, q, ref)):
        raise ValueError('incomplete paired trajectory')
    errors = [float(np.max(np.abs(h - q - ref)))]
    for name, s in [('prefill', slice(0, 16)), ('decode', slice(16, 64))]:
        span = row['spans'][name]
        if span['targets'] != len(h[s]):
            raise ValueError('changed scoring span')
        for key, vals in [('nll_h', h[s]), ('nll_q', q[s]), ('delta', h[s] - q[s])]:
            errors.append(abs(math.fsum(vals) / len(vals) - span[key]))
    if not all(math.isfinite(e) and e <= 1e-12 for e in errors):
        raise ValueError('independent likelihood disagrees with the sealed report')
    return max(errors)


def block_bound(deltas):
    """Same registered PCG64 draws; evaluate counts and order statistics independently."""
    d = np.asarray(deltas, dtype=np.float64)
    if d.shape != (32, 48) or not np.isfinite(d).all():
        raise ValueError('32 prompts and 48 decode targets each required')
    blocks = np.array([math.fsum(group.ravel()) / group.size for group in np.split(d, 8)])
    stream = np.random.Generator(np.random.PCG64(1607)).integers(8, size=400_000).reshape(-1, 8)
    samples = np.zeros(50_000)
    for j, value in enumerate(blocks):
        samples += np.count_nonzero(stream == j, axis=1) * (value / 8)
    samples.sort()
    rank = .95 * (len(samples) - 1)
    lo = math.floor(rank)
    upper = float(samples[lo] + (rank - lo) * (samples[lo+1] - samples[lo]))
    return dict(mean=math.fsum(blocks) / 8, upper=upper, **{'pass':upper <= math.log1p(.01)})
