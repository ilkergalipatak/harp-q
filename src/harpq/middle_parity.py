"""Prediction of the missing Q4 low bit from information in a middle packet."""
import numpy as np


def bins(high):
    if high.shape[-1] != 32 or high.dtype != np.uint8 or np.any(high > 7):
        raise ValueError("expected native 32-lane groups of three-bit codes")
    return np.searchsorted((96, 112, 128), high.sum(axis=-1), side="right")


class ParityFit:
    def __init__(self):
        self.mass = np.zeros(32)
        self.odd = np.zeros(32)

    def add(self, q, step, unknown):
        if (q.ndim != 3 or step.shape != q.shape[:2] or unknown.shape != q.shape[1:]
                or unknown.dtype != bool or q.dtype != np.uint8 or np.any(q > 15)
                or not np.isfinite(step).all()):
            raise ValueError("incompatible subgroup geometry or nonfinite scale")
        high = q >> 1
        key = (4*high + bins(high)[..., None])[:, unknown].ravel()
        w = np.broadcast_to(np.square(step, dtype="f8")[..., None], q.shape)[:, unknown].ravel()
        self.mass += np.bincount(key, weights=w, minlength=32)
        self.odd += np.bincount(key, weights=w*(q[:, unknown].ravel() & 1), minlength=32)

    def tables(self):
        mass, odd = self.mass.reshape(8, 4), self.odd.reshape(8, 4)
        total = mass.sum(1)
        code = np.divide(odd.sum(1), total, out=np.full(8, .5), where=total > 0)
        table = np.divide(odd, mass, out=code.repeat(4).reshape(8, 4), where=mass > 0)
        return table.astype("<f2"), code.astype("<f2")
