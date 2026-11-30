"""Opt-in, synchronous upload from an already verified immutable frame body (no NumPy staging)."""
import ctypes
import os
from pathlib import Path
from harpq.integrity import sha256_file

RUNTIME="095296727cfb5f51e5b3ae69a3cb88cbd7b6592f314ace0fdfc4e1d758c2aa85"


def geometry(body,width):
    if (type(body) is not bytes or type(width) is not int or width not in (64,80,82)
            or not 0<len(body)<=64<<20 or len(body)%width):
        raise ValueError("requires an immutable complete supported HQKA plane")
    return len(body)//width,width


class BodyUpload:
    def __init__(self,engine):
        import torch
        path=Path(torch.__file__).resolve().parents[1]/"nvidia/cuda_runtime/lib/libcudart.so.12"
        if sha256_file(path)!=RUNTIME:raise ValueError("unqualified CUDA runtime")
        self.lib=ctypes.CDLL(str(path),mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
        copy=self.lib.cudaMemcpyAsync
        copy.argtypes=[ctypes.c_void_p,ctypes.c_char_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_void_p]
        copy.restype=ctypes.c_int
        self.planes=self.bytes=0
        self.engine=engine;self.original=engine.host_plane,engine.device_plane

        def upload(body,width):
            shape=geometry(body,width)
            out=torch.empty(shape,dtype=torch.uint8,device="cuda")
            stream=torch.cuda.current_stream(out.device)
            # c_char_p borrows bytes; the explicit length includes embedded NULs.
            # Do not expose a mutable tensor alias to the verified host buffer.
            rc=copy(out.data_ptr(),body,len(body),1,stream.cuda_stream)  # cudaMemcpyHostToDevice
            if rc:raise RuntimeError(f"CUDA H2D failed: {rc}")
            stream.synchronize()  # source owner remains live until completion
            self.planes+=1;self.bytes+=len(body)
            return out
        engine.host_plane=lambda body:body
        engine.device_plane=upload

    def finish(self):
        self.engine.host_plane,self.engine.device_plane=self.original
        return dict(runtime=RUNTIME,planes=self.planes,bytes=self.bytes)
