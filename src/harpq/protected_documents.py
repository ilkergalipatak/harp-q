"""Score-blind article exclusion and registered draw for the protected-rate study."""
from bisect import bisect_right
from hashlib import sha256
import re

import numpy as np


def window_hits(corpus, prefix):
    """Every exact token-coordinate match, including overlapping and last-position hits."""
    x, y = np.asarray(corpus), np.asarray(prefix)
    if x.ndim != 1 or y.ndim != 1 or not len(y) or x.dtype.kind not in "iu" or y.dtype.kind not in "iu":
        raise ValueError("expected two integer ID streams and a nonempty query")
    n = len(y)
    if n > len(x):
        return []
    maybe = np.flatnonzero((x[:len(x)-n+1] == y[0]) & (x[n-1:] == y[-1]))
    return [int(i) for i in maybe if np.array_equal(x[i:i+n], y)]


def excluded_articles(cuts, spans):
    if (len(cuts) < 2 or list(cuts) != sorted(set(cuts))
            or any(type(x) is not int or x < 0 for x in cuts)):
        raise ValueError("invalid half-open source boundaries")
    used = set()
    for start, stop in spans:
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= cuts[-1]:
            raise ValueError("invalid historical source span")
        first = max(0, bisect_right(cuts, start) - 1)
        last = bisect_right(cuts, stop - 1) - 1
        used.update(range(first, last + 1))
    return used


def ranked_articles(source_sha, first64_by_row, count=16):
    if (not re.fullmatch("[0-9a-f]{64}", source_sha) or type(count) is not int or count < 1
            or len(first64_by_row) < count or any(type(k) is not int or k < 0
            or not re.fullmatch("[0-9a-f]{64}", v) for k, v in first64_by_row.items())):
        raise ValueError("incomplete article candidate set")
    def rank(row):
        return sha256(f"harpq-protected-rate-v1:{source_sha}:{row}".encode("ascii")).digest(), row
    picked = sorted(first64_by_row, key=rank)[:count]
    if len({first64_by_row[r] for r in picked}) != count:
        raise ValueError("duplicate selected window: no substitution")
    return picked
