"""Research bridge: one pinned compressed matrix and one device buffer on one CUDA stream."""
import ctypes as ct
import json
import torch
from harpq.anchor_native import CompactReader
from harpq.anchor_residency import choose_slots
from harpq.anchor_shared import SHARED,shared_shapes,verified_bf16
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import SHARDS


def attach_shared(root,index,engine,*,stream_input=False):
    from score_mistral_anchor import anchor_skeleton,MistralRotaryEmbedding
    net,state,order,shared,cfg=anchor_skeleton(index,engine)
    meta=json.loads(bound_bytes(root/'shared.json',SHARED,65536))
    if (meta['format']!='HQRA-SHARED-1' or meta['sources']!={k:list(v) for k,v in SHARDS.items()} or
            set(meta['tensors'])!=shared):raise ValueError('wrong auxiliary tensor package')
    host=device=0
    for n,shape in shared_shapes().items():
        parent,key=n.rsplit('.',1);module=net.get_submodule(parent)
        if list(getattr(module,key).shape)!=shape:raise ValueError('shared model geometry')
        if stream_input and n=='model.embed_tokens.weight':
            from harpq.qresident import PARENT
            if meta['tensors'][n]!=PARENT:raise ValueError('row input does not match shared package')
            # inputs_embeds bypasses this meta parameter; no payload allocated.
            continue
        words=verified_bf16(root/n,shape,meta['tensors'][n])
        t=torch.from_numpy(words).view(torch.bfloat16).to(device='cuda',dtype=torch.float32)
        host+=words.nbytes;device+=t.nbytes
        setattr(module,key,torch.nn.Parameter(t,requires_grad=False));del words,t
    net.model.rotary_emb=MistralRotaryEmbedding(cfg,device='cuda');net.eval()
    return net,state,order,host,device


class Fused:
    entrypoint='hq_anchor_project'

    def __init__(self,library):
        self.lib=ct.CDLL(str(library.resolve()))
        self.call=getattr(self.lib,self.entrypoint)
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


class CellFused(Fused):
    """MC1 authenticated payloads only; no signed-digit fallback."""
    entrypoint='hq_mc1_project'


class DirectEngine:
    def __init__(self,root,index,lib,crc,*,plan=None,gpu_bytes=0,ram_bytes=0,auth_workers=1,
                 fenced_upload=False,observe_fence=False,reader_type=CompactReader):
        self.index=index;self.reader=reader_type(root,index,direct=True,checksum=crc,auth_workers=auth_workers)
        self.op=Fused(lib);self.stream=torch.cuda.current_stream()
        self.host=torch.empty(self.reader.max_payload,dtype=torch.uint8,pin_memory=True)
        self.device=torch.empty_like(self.host,device=self.stream.device)
        self.history=[];self.sources=[]
        self.plan=None if plan is None else dict(plan)
        if self.plan is None and (gpu_bytes or ram_bytes):raise ValueError('cache requires fixed prefix table')
        self.slots={} if self.plan is None else choose_slots(index,self.plan,gpu_bytes,ram_bytes)
        self.pools={}
        for tier,dev in [('gpu',self.stream.device),('ram','cpu')]:
            count=sum(size for where,_,size in self.slots.values() if where==tier)
            self.pools[tier]=torch.empty(count,dtype=torch.uint8,device=dev)
        self.filled=set()
        self.event=torch.cuda.Event() if fenced_upload else None
        self.pending=False
        self.observing_disk=False
        self.fence_counts=dict(uploads=0,releases=0,disk_pending=0,disk_finished=0) if observe_fence else None

    def release_host(self):
        if self.pending:
            if self.fence_counts is not None:
                self.fence_counts['releases']+=1
                if self.observing_disk and self.event.query():self.fence_counts['disk_finished']+=1
            self.event.synchronize()
            self.pending=False
        self.observing_disk=False

    def close(self):
        try:self.release_host()
        finally:self.reader.close()

    def upload(self,buf,nh2d):
        if self.event is None:
            buf.copy_(self.host[:nh2d],non_blocking=False)
            return
        if self.pending:raise RuntimeError('previous copy still owns host staging')
        try:
            buf.copy_(self.host[:nh2d],non_blocking=True)
            self.event.record(self.stream)
        except BaseException:
            self.stream.synchronize()
            raise
        self.pending=True
        if self.fence_counts is not None:self.fence_counts['uploads']+=1

    def acquire(self,n,x,prefix):
        if x.device!=self.stream.device or self.stream!=torch.cuda.current_stream(x.device):
            raise RuntimeError('stage buffer and activations require one stream')
        depth=prefix[n]
        if self.plan is not None and self.plan[n]!=depth:raise ValueError('cache session prefix changed')
        tier,off,size=self.slots.get(n,(None,0,0))
        slot=None if tier is None else self.pools[tier][off:off+size]
        source=tier if n in self.filled else 'disk'
        if source=='gpu':
            buf=slot;nread=nh2d=0
        else:
            if source=='ram':
                nread,nh2d=0,size
                if self.event is not None:self.release_host()
                self.host[:size].copy_(slot)
            else:
                if self.event is not None and self.fence_counts is not None:
                    self.observing_disk=self.pending and not self.event.query()
                    self.fence_counts['disk_pending']+=int(self.observing_disk)
                depth,nread,nh2d=self.reader.load(n,depth,self.host.numpy(),
                    before_write=self.release_host if self.event is not None else None)
            # A missing optional stage is usable but cannot populate the full-prefix slot.
            admit=source=='disk' and tier is not None and depth==prefix[n]
            if admit and size!=nh2d:raise ValueError('cache slot length mismatch')
            buf=slot if admit and tier=='gpu' else self.device[:nh2d]
            # Copy and kernel share the stream. The next CPU write must also wait for DMA.
            self.upload(buf,nh2d)
            if admit:
                if tier=='ram':slot.copy_(self.host[:nh2d])
                self.filled.add(n)
        self.history.append((n,depth,nread,nh2d))
        self.sources.append(source)
        return buf,depth

    def linear(self,n,x,prefix):
        buf,depth=self.acquire(n,x,prefix)
        return self.op(buf,x,*self.index[n]['shape'],depth)
