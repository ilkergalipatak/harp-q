"""Exact fixed-input distortion lower bound (no cache; equal bytes per stage per call)."""
from math import isfinite


def best_prefixes(losses, cap):
    """Return minimum SSE, billed stages, and schedule; never skip the base layer."""
    if not losses or type(cap) != int or cap < len(losses):
        raise ValueError('budget cannot fund all base calls')
    states = {0: (0., ())}
    for row in losses:
        if len(row)!=4 or any(not isfinite(v) or v<0 for v in row):
            raise ValueError('expected four finite nonnegative prefix losses')
        nxt = {}
        for total, (loss, choices) in states.items():
            for p, delta in enumerate(row,1):
                cost = total+p
                if cost <= cap:
                    candidate = loss+delta, choices+(p,)
                    if cost not in nxt or candidate < nxt[cost]:
                        nxt[cost] = candidate
        states = nxt
    return min((loss,cost,choices) for cost,(loss,choices) in states.items())
