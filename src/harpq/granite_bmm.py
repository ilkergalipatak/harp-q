"""Candidate FP32 evaluation orders for BF16 dot products; diagnostic only."""
import numpy as np
from itertools import combinations,islice

def triple_batches(n):
    triples=combinations(range(n),3)
    while batch:=list(islice(triples,(16*64)//3)):yield batch

def reduce_lanes(data,lanes,layout,merge,*,pad_power=False):
    x=np.asarray(data)
    if (x.dtype!=np.float32 or not x.shape[-1] or lanes not in (1,2,4,8,16,32,64) or
            layout not in ("strided","contiguous") or merge not in ("adjacent","half")):
        raise ValueError("invalid reduction")
    width=x.shape[-1];effective=(1<<(width-1).bit_length()) if pad_power else width
    extra=effective-width+(-effective)%lanes
    if extra:x=np.pad(x,[(0,0)]*(x.ndim-1)+[(0,extra)])
    prefix=x.shape[:-1]
    a=x.reshape(*prefix,-1,lanes) if layout=="strided" else x.reshape(*prefix,lanes,-1).swapaxes(-1,-2)
    sums=np.zeros((*prefix,lanes),"f4")
    for i in range(a.shape[-2]):sums+=a[...,i,:]
    while sums.shape[-1]>1:
        h=sums.shape[-1]//2
        sums=sums[...,:h]+sums[...,h:] if merge=="half" else sums[...,::2]+sums[...,1::2]
    return sums[...,0]
