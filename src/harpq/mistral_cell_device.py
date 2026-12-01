"""Torch implementation of the MC1 decode; numerical evidence only."""
import numpy as np
import torch


def expand(parts,cols,shifts):
    raw=[torch.from_numpy(np.frombuffer(b,'u1').copy()).cuda() for b in parts]
    def digits(v):return ((v[:,None]>>shifts)&3).reshape(-1,128)
    scale=raw[0][:2*cols].view(torch.float16).float()[:,None]
    high=digits(raw[0][2*cols:]);base=(high&1)*4
    q=(base+(1 if len(raw)==1 else digits(raw[1]))).float()
    if len(raw)>2:
        k=digits(raw[2]);m=4
        if len(raw)==4:k=k*4+digits(raw[3]);m=16
        lo=(q-.5).clamp_min(0);hi=(q+.5).clamp_max(7)
        q=lo+(k.float()+.5)*((hi-lo)/m)
        q=torch.where((lo==0)&(k==0),0.,torch.where((hi==7)&(k==m-1),7.,q))
    return (torch.where(high>=2,-q,q)*scale).reshape(128,cols)
