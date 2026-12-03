"""Seven-of-fourteen prefix decisions; never rank with the withheld digits."""
import numpy as np


def pick(score, n):
    score = np.asarray(score)
    if (score.ndim < 1 or not 0 < n <= score.shape[-1] or
            not np.isfinite(score).all() or (score < 0).any()):
        raise ValueError("invalid group priorities")
    out = np.zeros(score.shape, dtype=bool)
    best = np.argsort(-score.astype(np.float64), axis=-1, kind="stable")[..., :n]
    np.put_along_axis(out, best, True, axis=-1)
    return out


def fit_fixed(fit_error, n):
    if fit_error.ndim != 2 or not len(fit_error):
        raise ValueError("expected fit positions by groups")
    return pick(fit_error.mean(axis=0), n)


def unpaid(error, bought):
    if bought.dtype != np.bool_ or bought.shape[-1] != error.shape[-1]:
        raise ValueError("incompatible purchase mask")
    return np.where(bought, 0., error).sum(axis=-1)


def byte_range(full, extra, n, steps):
    """Bounds, including adversarial choices on each independent low step."""
    if (extra.ndim != 2 or not 0 < n < extra.shape[1] or
            extra.dtype.kind not in "iu" or (extra <= 0).any() or steps < 1):
        raise ValueError("expected positive aligned-frame lengths")
    sizes = np.sort(extra, axis=1)
    omit = extra.shape[1] - n
    return (int(full - steps * int(sizes[:, -omit:].sum())),
            int(full - steps * int(sizes[:, :omit].sum())))
