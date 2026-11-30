"""Checks independent of torch and the native implementation."""
from hashlib import sha256
import numpy as np


def verify_greedy(scores,ids,prompt):
    z=np.asarray(scores);n=len(prompt)
    if (z.ndim!=2 or z.shape[0]!=len(ids) or not 0<n<len(ids) or
            list(ids[:n])!=list(prompt) or not np.isfinite(z).all() or
            not np.array_equal(z[n-1:-1].argmax(axis=1),ids[n:])):
        raise ValueError("changed prompt or non-greedy continuation")


def exact_rows(scores, pins, vocab=49152):
    scores=np.asarray(scores)
    if scores.dtype!=np.dtype("<f4") or scores.shape!=(len(pins),vocab) or not np.isfinite(scores).all():
        raise ValueError("incomplete or invalid full vocabulary")
    return [sha256(row.tobytes()).hexdigest()==pin for row,pin in zip(scores,pins,strict=True)]


def qualify_pair(a,b):
    if (not a["pass_full"] or not b["pass_full"] or a["group"]==b["group"] or
            any(a[k]!=b[k] for k in ("exe","scores","routes","io"))):
        raise ValueError("two distinct complete, reproducible workers required")
