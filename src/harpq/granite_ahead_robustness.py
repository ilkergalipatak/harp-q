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
