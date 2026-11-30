"""Two bounded staging slots. Host reuse waits for DMA; device reuse waits for its consumer."""
import numpy as np
import torch
from harpq.k_anchor import WIDTH
from harpq.k_resident import cost
from harpq.k_transfer import plane_spans
from k_lookahead_device import AheadResident


class TransferPair:
    def __init__(self, capacity, *, shared_stream=False):
        if type(capacity) is not int or not 0 < capacity <= 64<<20:
            raise ValueError("unexpected staging allocation")
        self.capacity=capacity
        self.host=[torch.empty(capacity,dtype=torch.uint8,pin_memory=True) for _ in range(2)]
        self.array=[t.numpy() for t in self.host]
        self.dev=[torch.empty(capacity,dtype=torch.uint8,device="cuda") for _ in range(2)]
        self.compute=torch.cuda.current_stream()
        self.stream=self.compute if shared_stream else torch.cuda.Stream()
        if not shared_stream:self.stream.wait_stream(self.compute)
        self.ready=[torch.cuda.Event() for _ in range(2)]
        self.consumed=[torch.cuda.Event() for _ in range(2)]
        self.count=0;self.active=None;self.closed=False
        self.trace=None

    def upload(self,parts,widths):
        if self.closed or self.active is not None or torch.cuda.current_stream()!=self.compute:
            raise RuntimeError("slot still in use, closed or wrong consumer")
        spans=plane_spans(tuple(map(len,parts)),widths,self.capacity)
        j=self.count%2
        if self.count>=2:
            self.ready[j].synchronize()
            self.stream.wait_event(self.consumed[j])
        for (a,b,_),part in zip(spans,parts,strict=True):
            np.copyto(self.array[j][a:b],np.frombuffer(part,dtype="u1"))
        total=spans[-1][1]
        with torch.cuda.stream(self.stream):
            start=stamp() if self.trace is not None else None
            self.dev[j][:total].copy_(self.host[j][:total],non_blocking=True)
            if start is not None:self.trace.append((start,stamp()))
            self.ready[j].record()
        self.compute.wait_event(self.ready[j])
        self.count+=1;self.active=j
        return [self.dev[j][a:b].view(-1,w) for a,b,w in spans]

    def release(self):
        if self.active is None or torch.cuda.current_stream()!=self.compute:
            raise RuntimeError("no matching slot consumer")
        self.consumed[self.active].record(self.compute)
        self.active=None

    def close(self):
        self.stream.synchronize();self.compute.synchronize();self.closed=True


def stamp():
    e=torch.cuda.Event(enable_timing=True);e.record();return e


class TransferResident(AheadResident):
    def __init__(self,*args,timeline=False,shared_stream=False,**kw):
        self.timeline=timeline;self.shared_stream=shared_stream;self.ring=None
        super().__init__(*args,**kw)
        self.capacity=self.staging_capacity()
        if timeline:
            original=self.project
            def timed(*args):
                start=stamp();y=original(*args);self.gemvs.append((start,stamp()));return y
            self.project=timed

    def staging_capacity(self):
        return max((cost(n,self.index[n])[1] for n in self.reader.index if self.slots.get(n)!="gpu"),default=0)

    def reset(self):
        super().reset()
        self.h2d=[];self.gemvs=[];self.transfers=[]
        if self.timeline:
            self.origin=stamp()
            if self.ring:
                self.ring.trace=self.h2d;self.ring.stream.wait_event(self.origin)

    def planes(self,name,depth):
        # Cold prefill still verifies frames and fills the unchanged persistent slots.
        if self.in_block is None or name in self.device or not name.startswith("blk."):
            return super().planes(name,depth)
        if name in self.host:
            parts,read,source=self.host[name][:depth],0,"ram"
        else:
            # Prefill may have executed a valid shorter prefix. Retry on demand and
            # only admit a completed chain via the original placement mechanism.
            if name in self.slots:return super().planes(name,depth)
            parts,read=self.disk_parts(name,depth);source="disk"
        if self.ring is None:
            self.ring=TransferPair(self.capacity,shared_stream=self.shared_stream)
            if self.timeline:self.ring.trace=self.h2d
        tv=self.ring.upload(parts,WIDTH[self.index[name]["kind"]])
        self.traffic.append([name,len(parts),read,sum(map(len,parts))])
        self.sources.append(source);self.transfers.append(name)
        return tv

    def linear(self,*args):
        try:return super().linear(*args)
        finally:
            if self.ring is not None and self.ring.active is not None:self.ring.release()

    def stats(self):
        result=dict(slot_bytes=self.capacity if self.ring else 0,uploads=self.transfers.copy())
        if self.shared_stream:result["shared_stream"]=True
        if self.timeline:
            for name,events in (("copy",self.h2d),("gemv",self.gemvs)):
                result[name]=[[self.origin.elapsed_time(a),self.origin.elapsed_time(b)] for a,b in events]
        return result
