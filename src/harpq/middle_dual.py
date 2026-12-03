"""Charged pre-known mask: store a second, self-contained endpoint for fixed low groups."""
import numpy as np


def fixed_dual(static_full, high, low, keep, low_calls):
    if high.shape != low.shape or high.shape != keep.shape or keep.dtype != np.bool_:
        raise ValueError("expected costs and fixed mask for the same groups")
    if min(high.min(),low.min(),low_calls) <= 0 or high.dtype.kind not in "iu" or low.dtype.kind not in "iu":
        raise ValueError("nonpositive or fractional costs")
    index = lambda n: ((64+64*n+4095)//4096)*4096
    n = int((~keep).sum())
    di = index(high.size+n)-index(high.size)
    # Budget is the primary study's nine model forwards. The new index is
    # reread at each. Store all fixed low variants, use the cheaper known endpoint.
    saving = int((high[~keep]-np.minimum(high[~keep],low[~keep])).sum())
    return static_full-low_calls*saving+9*di, int(low[~keep].sum())+di
