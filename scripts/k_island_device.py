"""Private host FFN temporaries inside a single GPU-hidden-state to GPU-hidden-state MLP."""
from time import perf_counter_ns
import torch
from harpq.k_host import eligible
from harpq.k_island import island_keys
from harpq.k_rows import NativeRows,RowDot
from k_rows_device import RowResident
from k_stage_budget_device import StageBudgetResident


class IslandCall:
    def __init__(self,keys,x):
        if not x.is_cuda or x.dtype!=torch.float32 or x.numel()!=x.shape[-1]:
            raise ValueError("island requires a single FP32 CUDA hidden state")
        self.keys,self.hidden,self.device,self.pos=keys,x,x.device,0
        start=perf_counter_ns()
        self.vec=x.flatten().contiguous().cpu().numpy()
        self.bill=[list(keys),self.vec.nbytes,0,perf_counter_ns()-start,0,0]

    def apply(self,key,x,index,host,dot):
        if self.pos>=3 or key!=self.keys[self.pos] or (self.pos<2 and x is not self.hidden):
            raise ValueError("different FFN or normalized hidden state")
        if self.pos==2 and (x.device.type!="cpu" or x.dtype!=torch.float32 or x.numel()!=x.shape[-1]):
            raise ValueError("invalid private gated activation")
        v=self.vec if self.pos<2 else x.flatten().contiguous().numpy()
        m=index[key];start=perf_counter_ns()
        result=dot(m["kind"],host[key],*m["shape"],v,"q8x2")
        self.bill[4]+=perf_counter_ns()-start
        y=torch.from_numpy(result).view(*x.shape[:-1],-1)
        self.pos+=1
        if self.pos==3:
            self.bill[2]=result.nbytes; start=perf_counter_ns()
            y=y.to(self.device);self.bill[5]=perf_counter_ns()-start
        return y


class IslandResident(StageBudgetResident):
    def reset(self):
        if getattr(self,"island",None) is not None:raise RuntimeError("unfinished host FFN")
        super().reset();self.island=None;self.calls=[]

    def scheduled_linear(self,name,x,arm):
        key=self.mapping[name]
        if self.island is None:
            keys=island_keys(key,self.index,self.host)
            if not keys:return super().scheduled_linear(name,x,arm)
            self.island=IslandCall(keys,x)
        y=self.island.apply(key,x,self.index,self.host,self.dot)
        self.traffic.append([key,len(self.host[key]),0,0]);self.sources.append("ram")
        if self.island.pos==3:
            self.calls.append(self.island.bill);self.island=None
        return y

    def stats(self):
        if self.island is not None:raise RuntimeError("unfinished host FFN at token boundary")
        return dict(super().stats(),islands=self.calls.copy())


class NativeIsland(IslandResident):
    def __init__(self,*args,rows_lib,**kw):
        super().__init__(*args,**kw);self.dot=RowDot(rows_lib)

    def reset(self):
        super().reset();self.admitted=[]

    def planes(self,name,depth):
        result=super().planes(name,depth)
        if eligible(name,self.host,1) and not isinstance(self.host[name],NativeRows):
            m=self.index[name]
            self.host[name]=self.dot.pack(m["kind"],self.host[name],*m["shape"])
            self.admitted.append([name,self.host[name].nbytes])
        return result

    occupancy=RowResident.occupancy

    def stats(self):
        return dict(super().stats(),island_rows=self.admitted.copy())
