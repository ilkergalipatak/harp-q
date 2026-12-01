"""Causal prompt NLL, before free-running continuation changes any input."""
import numpy as np

from .mistral_quality import token_losses


def losses(scores, document):
    x, ids = np.asarray(scores), np.asarray(document)
    if x.ndim != 2 or len(x) < 16 or ids.ndim != 1 or len(ids) < 17:
        raise ValueError("require 16 observed positions and 17 document IDs")
    return token_losses(x[None, :16], ids[None, 1:17])[0]
