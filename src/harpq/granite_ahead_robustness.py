"""Descriptive, paired uncertainty for the frozen single-request time study."""
import numpy as np

from .granite_read_ahead import compare


def summarize(periods, budget):
    compare(periods, budget)  # Same roster, finite-time and shape checks as the primary.
    x = np.asarray(periods, dtype=np.float64)
    outer, inner = x[[0, 3]].sum(axis=(0, 2)), x[[1, 2]].sum(axis=(0, 2))
    serial, ahead = (outer, inner) if budget == "tight" else (inner, outer)
    rng = np.random.Generator(np.random.PCG64(620451))
    draws = rng.integers(0, 8, size=(5000, 8))
    ratios = ahead[draws].sum(1) / serial[draws].sum(1)
    loo = (ahead.sum() - ahead) / (serial.sum() - serial)
    return {"prompt_mean_ratios": (ahead / serial).tolist(),
            "leave_one_out": [float(loo.min()), float(loo.max())],
            "upper95": float(np.quantile(ratios, .95))}


def crossover(tight, wide, host_tight, host_wide, device_tight, device_wide):
    t, w = np.asarray(tight), np.asarray(wide)
    peaks = np.asarray([host_tight, host_wide, device_tight, device_wide])
    if (t.shape != (2, 8, 16) or w.shape != t.shape or peaks.shape != (4, 2)
            or any(not np.isfinite(v).all() or v.min() <= 0 for v in (t, w, peaks))):
        raise ValueError("two matched periods, eight prompts and actual peaks required")
    ratios = t.mean(axis=(0, 2)) / w.mean(axis=(0, 2))
    mean, tail = float(t.mean()/w.mean()), float(np.quantile(t,.95)/np.quantile(w,.95))
    lower = max(host_tight) < min(host_wide) and max(device_tight) < min(device_wide)
    return {"mean_ratio": mean, "p95_ratio": tail, "prompt_wins": int((ratios < 1).sum()),
            "prompt_mean_ratios": ratios.tolist(), "observed": bool(lower and mean<1 and tail<1 and ratios.max()<1),
            "host_peaks": peaks[:2].tolist(), "tracked_device_peaks": peaks[2:].tolist()}
