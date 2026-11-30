"""Only group already-resident gate/up of the current single-token Mistral block."""
from time import perf_counter_ns
import numpy as np
import torch
from harpq.k_gate import PairDot,pair_keys
from harpq.k_qkv import OrderedResults
from k_host_device import HostResident


class GateResident(HostResident):
    def __init__(self,*args,gate_mode,pair_lib=None,**kwargs):
        self.pending=OrderedResults(2)
        super().__init__(*args,**kwargs)
        self.gate_mode=gate_mode
        self.pair=PairDot(pair_lib) if gate_mode=="pair" else None

    def reset(self):
        self.pending.require_empty();super().reset();self.gates=[]

    def calculate(self,x,keys):
        meta=[self.index[k] for k in keys];rows,cols=meta[0]["shape"]
        if (meta[1]["shape"]!=meta[0]["shape"] or not x.is_cuda or x.dtype!=torch.float32 or
            x.numel()!=cols or self.mode!="q8x2"):raise ValueError("incompatible resident FFN inputs")
        specs=[(m["kind"],self.host[k]) for k,m in zip(keys,meta)]
        start=perf_counter_ns();vec=x.reshape(-1).contiguous().cpu().numpy();copied=perf_counter_ns()
        if self.pair is None:
            out=np.stack([self.dot(k,parts,rows,cols,vec,self.mode) for k,parts in specs])
        else:out=self.pair(specs,rows,cols,vec)
        computed=perf_counter_ns();device=torch.from_numpy(out).to(x.device)
        self.gates.append([list(keys),vec.nbytes,out.nbytes,copied-start,computed-copied,perf_counter_ns()-computed])
        return tuple(v.reshape(*x.shape[:-1],rows) for v in device.unbind())

    def scheduled_linear(self,name,x,arm):
        k=self.mapping[name];keys=pair_keys(k,self.host)
        if not keys:
            self.pending.require_empty()
            return super().scheduled_linear(name,x,arm)
        if k==keys[0]:
            self.pending.require_empty()
            self.pending.begin(x,keys,self.calculate(x,keys))
        y=self.pending.take(x,k)
        self.traffic.append([k,len(self.host[k]),0,0]);self.sources.append("ram")
        return y

    def stats(self):
        self.pending.require_empty()
        return dict(super().stats(),gate_mode=self.gate_mode,gate_calls=self.gates.copy())
