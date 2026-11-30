"""Opt-in warm RAM-slot dot in the large row/scan full Mistral witness."""
import time
import torch
from qhost_down import Host,C,R

class HostDown:
    def __init__(self,engine,library):
        self.e=engine;self.host=Host(library);self.original=engine.linear
        self.x=torch.empty(C,dtype=torch.float32,pin_memory=True)
        self.y=torch.empty(R,dtype=torch.float32,pin_memory=True)
        self.begin()

    def begin(self):
        self.count=self.replaced=self.repack_ns=0

    def linear(self,n,x,plan):
        if not n.endswith(".down_proj"):return self.original(n,x,plan)
        tier,offset,size=self.e.slots[n];d=plan[n]
        if (tier!="ram" or d not in (3,4) or self.e.index[n]["shape"]!=[R,C]
                or x.shape!=(1,1,C) or x.dtype!=torch.float32 or x.device!=self.e.stream.device
                or torch.cuda.current_stream()!=self.e.stream or plan[n]!=self.e.plan[n]):
            raise ValueError("wrong large-budget down slot")
        slot=self.e.pools["ram"][offset:offset+size]
        if n not in self.e.filled:
            # GPU computes cold (including normal optional-prefix fallback).
            # The authenticated pinned source remains read-only until this call returns.
            result=self.original(n,x,plan)
            if n in self.e.filled:
                start=time.perf_counter_ns()
                self.host.repack(self.e.host[:size],slot,d);self.repack_ns+=time.perf_counter_ns()-start
            return result
        self.x.copy_(x.view(C),non_blocking=True);self.e.stream.synchronize()
        self.host.dot(slot,self.x,self.y,d)
        y=self.y.to(device=x.device,non_blocking=True).view(1,1,R)
        # The next call's synchronized D2H precedes reuse of private pinned y.
        self.e.history.append((n,d,0,0));self.e.sources.append("ram")
        self.count+=1;self.replaced+=size
        return y
