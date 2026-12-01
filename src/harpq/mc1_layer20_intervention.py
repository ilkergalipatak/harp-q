"""One post-hoc Shakespeare-64 boundary intervention; never a deployment selector."""
from hashlib import sha256
import numpy as np

SITE = (8,20)
PROMPT = '3ae09a9e692424d6fc8552a49fbf88adee09b93930a1818b1ed9aecaefa61717'
NATURAL = '26e6097cd5715e71783f444fbda61cc2e9891fd2f62858741fe9b33f072f43d2'
ISSUED = 'cf7947e6794345f2debf8ee927f528ba2fd322802ccaae11f1b9d3ab02fdeaa0'
PARENT = 'fada750e62c7a4402267a6b96db12c76484fff5d20fa5b8e8baf23bab8ae502c'
ARMS = ('sham','exchange')


def digest(ids, length, limit):
    a = np.asarray(ids)
    if a.shape != (length,) or a.dtype.kind not in 'iu' or a.min()<0 or a.max()>=limit:
        raise ValueError('invalid target identity')
    return sha256(a.astype('<u2').tobytes()).hexdigest()


class Boundary:
    def __init__(self, arm, prompt, horizon):
        if arm not in ARMS or horizon != 4 or digest(prompt,16,32000) != PROMPT:
            raise ValueError('not the registered development request')
        self.arm, self.done = arm, False

    def apply(self, pos, layer, natural):
        if (pos,layer) != SITE or self.done or digest(natural,59,448) != NATURAL:
            raise ValueError('wrong or repeated boundary')
        chosen = np.array(natural, dtype='i8', copy=True)
        if self.arm == 'exchange':
            chosen[-1] = 172
        if digest(chosen,59,448) != (ISSUED if self.arm=='exchange' else NATURAL):
            raise ValueError('intervention must copy exactly the issued last band')
        self.done = True
        return chosen

    def receipt(self):
        if not self.done: raise ValueError('intervention did not execute')
        return dict(arm=self.arm,site=list(SITE),natural_last=81,
                    applied_last=172 if self.arm=='exchange' else 81)
