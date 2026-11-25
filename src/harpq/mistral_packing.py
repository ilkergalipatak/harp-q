"""Offline only. Same four LS-refined int2 stages, in 128-row aligned slices."""
import ctypes as ct
from pathlib import Path
import numpy as np
import torch
from .quantization import ProgressiveQuantizedMatrix, ProgressiveStage


def native_checksum(library):
    fn=ct.CDLL(str(Path(library).resolve())).hq_crc32c
    fn.argtypes=[ct.c_char_p,ct.c_size_t]; fn.restype=ct.c_uint32
    def checksum(data):
        if not isinstance(data,bytes): raise TypeError('expected immutable packet bytes')
        return fn(data,len(data))
    if checksum(b'123456789')!=0xe3069283: raise ValueError('incorrect CRC32C library')
    return checksum


@torch.inference_mode()
def quantize_aligned(weight):
    rows,cols=weight.shape
    if not rows or not cols or rows%128 or cols%128: raise ValueError('expected tile-aligned matrix')
    packed=np.empty((4,rows,cols//4),dtype='u1')
    scales=np.empty((4,rows//128,cols//128,128,1),dtype='f2')
    for r in range(0,rows,128):
        residual=weight[r:r+128].to(device='cuda',dtype=torch.float32).reshape(-1,128)
        if not residual.isfinite().all().item(): raise ValueError('nonfinite checkpoint')
        def codes(scale):
            denom=torch.where(scale==0,1.,scale)
            quotient=(residual.double()/denom.double()).float()
            return torch.where(scale==0,0.,torch.round(quotient).clamp(-2,1))
        for s in range(4):
            scale=(residual.abs().amax(1,keepdim=True).double()/1.5).float()
            double=residual.double()
            for _ in range(4):
                c=codes(scale).double()
                d=c.square().sum(1,keepdim=True)
                scale=torch.where(d!=0,((double*c).sum(1,keepdim=True)/d).float(),scale).clamp_min(0)
            half=scale.half()
            if not half.isfinite().all().item(): raise ValueError('FP16 scale overflow')
            scale=half.float(); c=codes(scale)
            residual=residual-c*scale
            u=(c.to(torch.uint8)&3).view(128,-1,4)
            b=u[:,:,0]|(u[:,:,1]<<2)|(u[:,:,2]<<4)|(u[:,:,3]<<6)
            packed[s,r:r+128]=b.cpu().numpy()
            scales[s,r//128,:,:,0]=half.view(128,cols//128).T.cpu().numpy()
    return ProgressiveQuantizedMatrix((rows,cols),(rows,cols),(128,128),128,
               tuple(ProgressiveStage(packed[s].ravel(),scales[s]) for s in range(4)))
