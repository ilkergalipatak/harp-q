"""Exact selected-band expansion; importing the CPU reference does not require Torch."""
import ctypes
from hashlib import sha256

import numpy as np


def periods():
    return (('eager',0),('fused',0),('folded',1),('folded',2),('fused',3),('eager',3))


def decision(endpoints, eager_peaks, fused_peaks):
    if len(endpoints)!=2 or len(eager_peaks)!=4 or len(fused_peaks)!=4:
        raise ValueError('both endpoints and both rounds required')
    return (all(len(m['round_ratios'])==2 and max(m['round_ratios'])<=.95 and m['ratio_ci95'][1]<1
                and m['wide']['p95_ms']<=m['folded']['p95_ms'] for m in endpoints)
            and all(0<f<=e for e,f in zip(eager_peaks,fused_peaks)))


def vectors():
    codes=np.tile(np.arange(256,dtype='u1'),128)
    half=np.array([0.,-0.,1.,-1.,2.**-24,-2.**-24,65504.,-65504.],dtype='f2')
    scales=np.repeat(np.resize(half,128).astype('f4'),1024).reshape(256,512)
    bits=np.unpackbits(codes,bitorder='little').reshape(-1,2).astype('i1')
    digit=(bits[:,0]-2*bits[:,1]).reshape(256,512)
    return codes,scales,(scales*digit)*np.float32(.25)


class Unpack:
    def __init__(self,path):
        import torch
        self.torch=torch
        self.lib=ctypes.CDLL(str(path))
        self.op=self.lib.harpq_marian_unpack
        self.op.argtypes=[ctypes.c_void_p]*4
        self.op.restype=ctypes.c_int
        self.calls=0

    def __call__(self,codes,scales):
        t=self.torch
        if (codes.shape!=(32768,) or scales.shape!=(256,512) or codes.dtype!=t.uint8 or scales.dtype!=t.float32
                or codes.device!=scales.device or codes.device!=t.device('cuda:0') or t.cuda.current_device()!=0
                or not codes.is_contiguous() or not scales.is_contiguous()):
            raise ValueError('expected one contiguous selected band on GPU 0')
        out=t.empty_like(scales)
        status=self.op(codes.data_ptr(),scales.data_ptr(),out.data_ptr(),t.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError(f'Marian unpack CUDA status {status}')
        self.calls+=1
        return out


def verify_device(path,eager=None):
    import torch
    from .integrity import sha256_file
    codes,scales,gold=vectors()
    op=Unpack(path);stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        c,s=(torch.from_numpy(x).cuda() for x in (codes,scales))
        result=op(c,s)
        if eager is not None and not torch.equal(result.view(torch.int32),eager(c,s).view(torch.int32)):
            raise ValueError('fused differs from eager GPU output')
        actual=result.cpu().numpy().tobytes()
    if actual!=gold.tobytes() or op.calls!=1 or not stream.cuda_stream:
        raise ValueError('fused result differs from independent FP32 bits')
    return dict(library=sha256_file(path),values=gold.size,nondefault=True,eager=eager is not None,
                sha256=sha256(actual).hexdigest())


def admission(proof):
    gold=vectors()[2]
    if proof!=dict(library=proof['library'],values=gold.size,eager=True,nondefault=True,
                   sha256=sha256(gold.tobytes()).hexdigest()):
        raise ValueError('unqualified CUDA arithmetic')
    return proof['library']
