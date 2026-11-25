"""Sampling and paired uncertainty for the sealed upper-prefix Mistral study."""
import numpy as np

from .suffix_gate import suffix_gate
from .w4_confirmation import nearest_start

UPPER_PROTOCOL='44b5026c48d21e39c29430b465390f6ee0b458ca4b7c81334e6715f1aec3f35d'


def score_input(protocol,mode,half):
    if mode in ('old','repaired','native') and half is None:
        return 'ids.npy',protocol['ids']
    if mode in ('original','q6_k','q4_k_m') and half in (0,1):
        return f'half{half}.npy',protocol['halves'][half]
    raise ValueError('invalid arm or half for the frozen study')


def upper_starts(count, older_intervals, w4_starts):
    exclusions=list(older_intervals)+[(s,s+65) for s in w4_starts]
    starts=[nearest_start(i*count//64,(i+1)*count//64,exclusions) for i in range(64)]
    if any(a+129>b for a,b in zip(starts,starts[1:])):
        raise ValueError('selected windows lack the inter-window guard')
    return starts


def upper_gate(*losses):
    clusters=[]
    for raw in losses:
        a=np.asarray(raw,dtype='f8')
        if a.shape!=(64,64) or not np.isfinite(a).all() or a.min()<0:
            raise ValueError('need 64 complete windows in original text order')
        clusters.append(a.reshape(32,2,64).mean(axis=1))
    return suffix_gate(*clusters)
