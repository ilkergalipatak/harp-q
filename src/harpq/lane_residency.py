"""Physical-accounting and paired calibration gates for the even-layer tail cache."""
import numpy as np

CONFIRM_PANEL = "6038e49cbb08177585d0686f9fcda30130309c331c673091b6bd11ba2de435c5"


def verify_residency(cold, stream, cache):
    if (list(cold) != [560 << 20, 238 << 20, 210 << 20]
            or list(stream) != [1120 << 20, 476 << 20, 0] or cache != 210 << 20):
        raise ValueError("wrong warm fill, recurring prefix or device cache charge")


def classify(losses):
    if set(losses) != {"resident", "q4", "static", "middle"}:
        raise ValueError("missing or unexpected comparison arm")
    rows = {k: np.asarray(v, dtype=np.float64) for k, v in losses.items()}
    if any(v.shape != (64,) or not np.isfinite(v).all() or (v < 0).any() for v in rows.values()):
        raise ValueError("expected 64 matched finite per-history NLLs")
    return _assess(rows, 620735)


def confirm(folds):
    if set(folds) != {"resident", "q4", "static"}:
        raise ValueError("wrong confirmation arms")
    rows = {}
    for k, v in folds.items():
        matrix = np.asarray(v, dtype=np.float64)
        if matrix.shape != (4, 64) or not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError("expected four finite nonnegative shards of 64 histories")
        rows[k] = matrix.T.ravel()
    return _assess(rows, 620740)


def trace_targets(lz, known):
    if lz.shape!=(64,64) or known.shape!=(64,63):
        raise ValueError("wrong compact reference panel")
    return np.asarray(lz[:,15:24],dtype=np.float64)-np.asarray(known[:,15:24],dtype=np.float64)


def classify_live_trace(losses):
    """Development only: one prefill prediction + eight decode targets per history."""
    if set(losses)!={"mixed","q4","static","high","middle"}:
        raise ValueError("incomplete mixed-history comparison")
    rows={k:np.asarray(v,dtype=np.float64) for k,v in losses.items()}
    if any(v.shape!=(64,9) or not np.isfinite(v).all() or (v<0).any() for v in rows.values()):
        raise ValueError("expected 64 finite, nonnegative, matched 9-position traces")
    return _assess({k:v.mean(1) for k,v in rows.items()},620741,candidate="mixed")


def _assess(rows, seed, *, candidate="resident"):
    n = len(rows[candidate])
    ix = np.random.default_rng(seed).integers(n, size=(10000, n))
    effects = {}
    for k in (key for key in rows if key != candidate):
        d = rows[candidate] - rows[k]
        log_effect = [d.mean(), np.quantile(d[ix].mean(1), .95), d[:n//2].mean(), d[n//2:].mean()]
        effects[k] = (100*np.expm1(log_effect)).tolist()
    return dict(ppl={k: float(np.exp(v.mean())) for k, v in rows.items()}, effects=effects,
                passed=max(effects["q4"][1:]) <= 1 and max(effects["static"][1:]) < 0)
