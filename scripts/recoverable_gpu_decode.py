"""Packed HQRPAIR1 dequantization on the eager Mistral quality graph."""
import torch
from zero_pairs_cuda_decode import half, unpack


def digits(plane):
    z = unpack(plane).reshape(-1,4,1,32)
    shifts = torch.arange(0,8,4,device=z.device,dtype=torch.uint8).view(1,1,2,1)
    return ((z >> shifts) & 3).reshape(-1,128*4096)


def decode(parent, child, centers, paid):
    # Stripes are in layer, paired-row group, gate/up order. The caller
    # allocates missing child slots on device; they are never read from disk.
    p = parent.reshape(-1,163840)
    meta = p[:,:32768].reshape(-1,16)
    hi = digits(p[:,32768:])
    lo = torch.where(paid.reshape(-1,1), digits(child).float(),
                     centers.reshape(-1,4).gather(1,hi.long()))
    q = (4*hi+lo).reshape(-1,8,32)
    s,m,b = meta[:,4:8],meta[:,8:12],meta[:,12:16]
    scale = torch.cat((s&63,(b&15)|((s>>2)&48)),1)
    minimum = torch.cat((m&63,(b>>4)|((m>>2)&48)),1)
    return (((half(meta[:,:2])*scale)[:,:,None]*q) -
            (half(meta[:,2:4])*minimum)[:,:,None]).reshape(-1,128,4096)
