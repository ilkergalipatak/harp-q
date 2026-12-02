"""Fit-only channel ranking and canonical fixed-cardinality subset wire code."""
from math import comb
from operator import index

import numpy as np


def choose(energy, group_step2, count):
    """Rank all columns together; smaller channel index wins an exact tie."""
    e, s = (np.asarray(v, dtype=np.float64) for v in (energy, group_step2))
    if (e.ndim != 1 or s.ndim != 1 or e.size != s.size * 32
            or not 0 < count <= e.size or (e < 0).any() or (s < 0).any()):
        raise ValueError("invalid channel energy, group costs, or purchase count")
    score = e * np.repeat(s, 32)
    if not np.isfinite(score).all():
        raise ValueError("nonfinite channel priorities")
    return np.sort(np.argsort(-score, kind="stable")[:count])


def _geometry(width, count):
    if not 0 < count <= width:
        raise ValueError("invalid subset geometry")
    limit = comb(width, count)
    return limit, ((limit - 1).bit_length() + 7) // 8


def pack(ids, width):
    """Colexicographic rank of a strictly increasing subset."""
    try:
        ids = tuple(index(v) for v in ids)
    except TypeError as exc:
        raise ValueError("channel IDs must be integers") from exc
    _, size = _geometry(width, len(ids))
    if ids[0] < 0 or ids[-1] >= width or any(a >= b for a, b in zip(ids, ids[1:])):
        raise ValueError("expected sorted distinct in-range channels")
    rank = sum(comb(v, j) for j, v in enumerate(ids, 1))
    return rank.to_bytes(size, "little")


def unpack(wire, width, count):
    limit, size = _geometry(width, count)
    rank = int.from_bytes(wire, "little")
    if len(wire) != size or rank >= limit:
        raise ValueError("noncanonical channel selector")
    ids = [0] * count
    ceiling = width
    for j in range(count, 0, -1):
        lo, hi = j - 1, ceiling
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if comb(mid, j) <= rank:
                lo = mid
            else:
                hi = mid
        ids[j - 1] = ceiling = lo
        rank -= comb(lo, j)
    return tuple(ids)
