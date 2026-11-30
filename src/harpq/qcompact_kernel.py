"""Typed single-token entry into the checked compact W4 + detached W6 page kernel."""
import ctypes as ct
import torch

class Mixed:
    def __init__(self,path):
        self.lib=ct.CDLL(str(path.resolve()));self.fn=self.lib.hq_anchor_mixed_pages
        P=ct.c_void_p;S=ct.c_size_t;I=ct.c_int
        self.fn.argtypes=[P,S,P,S,P,P,P,I,I,P];self.fn.restype=I

    def __call__(self,base,pages,slot,x,rows):
        tensors=(base,pages,slot,x)
        if (not torch.is_inference_mode_enabled() or not x.is_cuda or
                any(v.device!=x.device or not v.is_contiguous() for v in tensors) or
                x.shape!=(1,1,4096) or x.dtype!=torch.float32 or base.dtype!=torch.uint8 or
                pages.dtype!=torch.uint8 or slot.dtype!=torch.int32 or
                base.ndim!=1 or pages.ndim!=1 or slot.shape!=(rows//4,) or
                rows<=0 or rows%128 or base.numel()!=rows//128*4096*66 or
                not 0<pages.numel()<=rows//4*4096 or pages.numel()%4096):
            raise ValueError("invalid W4 + HQLF0001 device arguments")
        y=x.new_empty((1,1,rows))
        rc=self.fn(base.data_ptr(),base.numel(),pages.data_ptr(),pages.numel(),slot.data_ptr(),
                   x.data_ptr(),y.data_ptr(),rows,4096,torch.cuda.current_stream(x.device).cuda_stream)
        if rc:raise RuntimeError(f"mixed page launch: {rc}")
        return y
