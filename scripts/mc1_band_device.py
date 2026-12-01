"""Restricted batch-one bridge for the opt-in MBL1 qualification."""
import ctypes as ct
import torch


class BandGEMV:
    def __init__(self,path,table=None):
        self.lib=ct.CDLL(str(path.resolve()))
        self.call=self.lib.hq_mbl1_gemv if table is None else self.lib.hq_mbl1_fallback
        p,s,i=ct.c_void_p,ct.c_size_t,ct.c_int
        self.call.argtypes=[p,s,p,s,p,p,i,i,i,p]+([] if table is None else [p,s]);self.call.restype=i
        self.table=table

    def __call__(self,prefix,leaf,x,rows,cols,depth):
        if (not torch.is_inference_mode_enabled() or not x.is_cuda or x.device.index!=torch.cuda.current_device() or
                x.dtype!=torch.float32 or x.shape!=(cols,) or not x.is_contiguous() or
                any(t.device!=x.device or t.ndim!=1 or t.dtype!=torch.uint8 or not t.is_contiguous()
                    for t in (prefix,leaf))):
            raise ValueError('need compact CUDA bytes and one resident contiguous FP32 activation')
        t=self.table
        if t is not None and (t.device!=x.device or t.dtype!=torch.uint8 or t.shape!=(4096,) or
                              not t.is_contiguous()):raise ValueError('need resident authenticated aligned table')
        extra=() if t is None else (t.data_ptr(),t.numel())
        y=x.new_empty(rows)
        rc=self.call(prefix.data_ptr(),prefix.numel(),leaf.data_ptr(),leaf.numel(),x.data_ptr(),y.data_ptr(),
                     rows,cols,depth,torch.cuda.current_stream(x.device).cuda_stream,*extra)
        if rc:raise RuntimeError(f'MBL1 CUDA error {rc}')
        return y
