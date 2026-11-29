"""Research bridge: one pinned compressed matrix and one device buffer on one CUDA stream."""
import ctypes as ct
import torch
from harpq.anchor_native import CompactReader


class Fused:
    def __init__(self,library):
        self.lib=ct.CDLL(str(library.resolve()))
        self.call=self.lib.hq_anchor_project
        self.call.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,
                            ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
        self.call.restype=ct.c_int

    def __call__(self,data,x,rows,cols,depth):
        if (not torch.is_inference_mode_enabled() or not data.is_cuda or x.device!=data.device or
                data.device.index!=torch.cuda.current_device() or data.dtype!=torch.uint8 or data.ndim!=1 or
                not data.is_contiguous() or x.dtype!=torch.float32 or x.ndim!=3 or x.shape[-1]!=cols):
            raise ValueError('expected compact CUDA input and FP32 activations')
        x=x.contiguous();y=x.new_empty((*x.shape[:-1],rows))
        rc=self.call(data.data_ptr(),data.numel(),x.data_ptr(),y.data_ptr(),rows,cols,depth,
                     x.shape[0]*x.shape[1],torch.cuda.current_stream(x.device).cuda_stream)
        if rc:raise RuntimeError(f'HQRA CUDA projection failed: {rc}')
        return y


class DirectEngine:
    def __init__(self,root,index,lib,crc):
        self.index=index;self.reader=CompactReader(root,index,direct=True,checksum=crc)
        self.op=Fused(lib);self.stream=torch.cuda.current_stream()
        self.host=torch.empty(self.reader.max_payload,dtype=torch.uint8,pin_memory=True)
        self.device=torch.empty_like(self.host,device=self.stream.device)
        self.history=[]

    def linear(self,n,x,prefix):
        if x.device!=self.stream.device or self.stream!=torch.cuda.current_stream(x.device):
            raise RuntimeError('stage buffer and activations require one stream')
        depth,nread,nh2d=self.reader.load(n,prefix[n],self.host.numpy())
        buf=self.device[:nh2d]
        # Blocking H2D protects pinned staging reuse. Same stream orders device reuse after last GEMV.
        buf.copy_(self.host[:nh2d],non_blocking=False)
        self.history.append((n,depth,nread,nh2d))
        return self.op(buf,x,*self.index[n]['shape'],depth)
