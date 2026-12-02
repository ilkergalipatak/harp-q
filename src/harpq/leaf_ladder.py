"""Per-layer physical leaf allocations fixed before the equal-byte study."""
import numpy as np
from .channel_bands import LEAF

ARMS={'w6-23':(23,23,23,23),'wide30':(30,30,30,2),'shallow46':(46,46,0,0)}


def counts(name):
    if name not in ARMS:raise ValueError('unknown leaf ladder')
    return ARMS[name]


def extent_lengths(name,ranked):
    rank=np.asarray(ranked)
    if rank.dtype.kind not in 'iu' or not np.array_equal(np.sort(rank),np.arange(112)):
        raise ValueError('expected complete physical band rank')
    z=np.zeros(112,'u1')
    for k in counts(name):z[rank[:k]]+=1
    return z


def leaf_span(band,number):
    if type(band)!=int or not 0<=band<112 or type(number)!=int or number not in (2,3,4):
        raise ValueError('invalid purchased group prefix')
    return band*4*LEAF,number*LEAF,112*4*LEAF
