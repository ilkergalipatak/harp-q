"""Checks independent of torch and the native implementation."""
from hashlib import sha256
import numpy as np


def exact_rows(scores, pins, vocab=49152):
    scores=np.asarray(scores)
    if scores.dtype!=np.dtype("<f4") or scores.shape!=(len(pins),vocab) or not np.isfinite(scores).all():
        raise ValueError("incomplete or invalid full vocabulary")
    return [sha256(row.tobytes()).hexdigest()==pin for row,pin in zip(scores,pins,strict=True)]


def qualify_pair(a,b):
    if (not a["pass_full"] or not b["pass_full"] or a["group"]==b["group"] or
            any(a[k]!=b[k] for k in ("exe","scores","routes","io"))):
        raise ValueError("two distinct complete, reproducible workers required")
