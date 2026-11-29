"""Research bridge: one pinned compressed matrix and one device buffer on one CUDA stream."""
import ctypes as ct
import json
import torch
from harpq.anchor_native import CompactReader
from harpq.anchor_shared import SHARED,shared_shapes,verified_bf16
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import SHARDS


def attach_shared(root,index,engine):
    from score_mistral_anchor import anchor_skeleton,MistralRotaryEmbedding
    net,state,order,shared,cfg=anchor_skeleton(index,engine)
    meta=json.loads(bound_bytes(root/'shared.json',SHARED,65536))
    if (meta['format']!='HQRA-SHARED-1' or meta['sources']!={k:list(v) for k,v in SHARDS.items()} or
            set(meta['tensors'])!=shared):raise ValueError('wrong auxiliary tensor package')
    host=device=0
    for n,shape in shared_shapes().items():
        parent,key=n.rsplit('.',1);module=net.get_submodule(parent)
        if list(getattr(module,key).shape)!=shape:raise ValueError('shared model geometry')
        words=verified_bf16(root/n,shape,meta['tensors'][n])
        t=torch.from_numpy(words).view(torch.bfloat16).to(device='cuda',dtype=torch.float32)
        host+=words.nbytes;device+=t.nbytes
        setattr(module,key,torch.nn.Parameter(t,requires_grad=False));del words,t
    net.model.rotary_emb=MistralRotaryEmbedding(cfg,device='cuda');net.eval()
    return net,state,order,host,device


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
