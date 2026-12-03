"""Select frozen confirmation rows and authenticate each complete score vector."""
from hashlib import sha256

import numpy as np


def pair(inputs, period, block):
    if ([v[0] for v in inputs] != list(range(48, 64))
            or type(period) != int or period not in (0, 1)
            or type(block) != int or block not in range(8)):
        raise ValueError("invalid frozen input selection")
    a, b = (v[0] for v in inputs[2 * block:2 * block + 2])
    return (b, a) if period else (a, b)


def score_evidence(stream, pins):
    for pin in pins:
        data = stream.read(32_000 * 4)
        if (len(data) != 128_000 or sha256(data).hexdigest() != pin
                or not np.isfinite(np.frombuffer(data, dtype='<f4')).all()):
            raise ValueError("missing, different or nonfinite full score vector")
    if stream.read(1):
        raise ValueError("extra score data")
    return len(pins)
