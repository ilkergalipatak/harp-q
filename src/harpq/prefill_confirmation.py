"""Score-blind schedule for one untouched clock panel from the existing development bank."""
from hashlib import sha256
import numpy as np


def freeze(ids):
    if ids.dtype!=np.dtype('<i8') or ids.shape!=(64,64) or ids.min()<0 or ids.max()>=32000:
        raise ValueError('invalid development token bank')
    inputs=[]
    for width in (16,25):
        pins=[sha256(v[:width].tobytes()).hexdigest() for v in ids]
        if len(set(pins[48:]))!=16 or set(pins[:48])&set(pins[48:]):
            raise ValueError('confirmation input overlaps another development row')
        inputs.append(pins[48:])
    modes=('base','serial','early');jobs=[]
    for period in (0,1):
        for b in (range(8) if not period else reversed(range(8))):
            k=b%3;order=modes[k:]+modes[:k]
            if bool(b%2)!=bool(period):order=order[::-1]
            jobs.extend([period,b,m] for m in order)
    return dict(inputs=[[i,*p] for i,p in enumerate(zip(*inputs,strict=True),48)],jobs=jobs)
