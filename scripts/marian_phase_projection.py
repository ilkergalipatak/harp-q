"""Diagnostic-only fenced execution of the qualified dynamic fc2 path."""
from time import perf_counter_ns
import torch
import torch.nn.functional as F
from marian_cached_projection import CachedProjection
from run_marian_bands import energy_band,unpack_delta


def mark():
    torch.cuda.synchronize()
    return perf_counter_ns()


class FencedProjection(CachedProjection):
    def __init__(self,*args,split_fetch=False):
        super().__init__(*args)
        self.samples=[]
        if split_fetch:
            from harpq.marian_fetch import monitor
            self.fetch_records=monitor(self.reader)
        def observe(fn,slot):
            def measured(*args):
                start=perf_counter_ns()
                answer=fn(*args)
                if self.nested[slot]:raise RuntimeError('duplicate physical transfer')
                self.nested[slot]=perf_counter_ns()-start
                return answer
            return measured
        self.reader.fetch=observe(self.reader.fetch,0)
        self._stage=observe(self._stage,1)
        self._upload=observe(self._upload,2)

    def forward(self,x):
        if self.arm!='dynamic' or tuple(x.shape)!=(1,1,2048) or not x.is_cuda:
            raise ValueError('only the one-token dynamic decoder is profiled')
        self.nested=[0,0,0]
        t=[mark()]
        band=energy_band(x);t.append(mark())
        base=F.linear(x,self.base,self.bias);t.append(mark())
        codes,_=self.get_codes(band,x.device);t.append(mark())
        if codes is None:raise ValueError('incomplete trained diagnostic pack')
        sl=slice(band*256,(band+1)*256)
        delta=unpack_delta(codes,self.scales[sl]);t.append(mark())
        y=base+x[...,sl] @ delta;t.append(mark())
        self.samples.append(t+self.nested)
        self.rows.append([band,band,[]])
        return y
