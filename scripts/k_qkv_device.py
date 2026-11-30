"""Registered demand-filled RAM weights stay put; transient normalized input/output only."""
from time import perf_counter_ns
import numpy as np
import torch
from harpq.k_qkv import triplet,rotary_rows,OrderedResults
from k_host_device import HostResident


class QkvResident(HostResident):
    def __init__(self,*args,qkv_mode,**kw):
        if qkv_mode not in ("separate","group"):raise ValueError("unknown QKV path")
        self.qkv_mode=qkv_mode;self.pending=OrderedResults()
        super().__init__(*args,**kw)

    def reset(self):
        self.pending.require_empty()
        super().reset()
        self.calls=[]

    def calculate(self,x,keys):
        if x.dtype!=torch.float32 or not x.is_cuda or x.numel()!=x.shape[-1]:
            raise ValueError("expected one GPU activation")
        start=perf_counter_ns();vec=x.reshape(-1).contiguous().cpu().numpy();copied=perf_counter_ns()
        outputs=[]
        for key in keys:
            m=self.index[key]
            out=self.dot(m["kind"],self.host[key],*m["shape"],vec,self.mode)
            outputs.append(rotary_rows(key.split(".")[2][-1],out))
        packed=np.concatenate(outputs) if len(outputs)>1 else outputs[0]
        computed=perf_counter_ns()
        device=torch.from_numpy(packed).to(x.device)
        result=[v.reshape(*x.shape[:-1],-1) for v in device.split([len(o) for o in outputs])]
        self.calls.append([list(keys),vec.nbytes,packed.nbytes,copied-start,computed-copied,perf_counter_ns()-computed])
        return result

    def scheduled_linear(self,name,x,arm):
        key=self.mapping[name];keys=triplet(key,self.host)
        if not keys:
            self.pending.require_empty()
            return super().scheduled_linear(name,x,arm)
        if self.qkv_mode=="group":
            if key==keys[0]:
                self.pending.require_empty()
                self.pending.begin(x,keys,self.calculate(x,keys))
            y=self.pending.take(x,key)
        else:
            y,=self.calculate(x,(key,))
        self.traffic.append([key,len(self.host[key]),0,0]);self.sources.append("ram")
        return y

    def stats(self):
        self.pending.require_empty()
        return dict(super().stats(),qkv=self.calls.copy(),qkv_mode=self.qkv_mode)
