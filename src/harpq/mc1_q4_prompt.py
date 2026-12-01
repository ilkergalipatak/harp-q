"""Exact 16-input conventional control; duplicate order is not a second sample."""
import numpy as np


def request(rows, reverse):
    a=np.asarray(rows)
    if a.shape!=(8,17) or a.dtype.kind not in 'iu' or a.min()<0 or a.max()>=32000:
        raise ValueError('expected eight prefixes and their shifted target')
    return ' '.join(map(str,(a[::-1] if reverse else a)[:,:16].ravel())).encode('ascii')


def control(a,b):
    if (a.shape!=b.shape or a.ndim!=3 or a.shape[:2]!=(8,16) or
            a.dtype!=np.float32 or b.dtype!=a.dtype or not np.isfinite(a).all() or
            not np.array_equal(a.view('u4'),b[::-1].view('u4'))):
        raise ValueError('reversing independent prompts changed a Q4 output bit')
