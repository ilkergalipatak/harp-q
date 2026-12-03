"""Physical read observer for the G23 Mistral experiment; index always read alone."""
import mmap
import os
from time import perf_counter_ns

from live_extents import PhaseReader, phase_keys


class LiveDirect:
    def __init__(self, bank, mode):
        if mode not in ("single","merged"):
            raise ValueError("unknown direct read mode")
        self.bank = bank
        self.buf = mmap.mmap(-1, 8<<20)
        self.reader = PhaseReader(len(self.buf),self.fetch,mode=="merged")
        self.calls, self.io_ns = [], 0
        bank.io = self.frame

    def fetch(self, stage, offset, size):
        with memoryview(self.buf)[:size] as v:
            start = perf_counter_ns()
            n = os.preadv(self.bank.fd[stage],[v],offset)
            self.io_ns += perf_counter_ns()-start
            if n!=size:
                raise OSError("incomplete O_DIRECT range")
            self.bank.paid += n
            self.calls.append((stage,offset,n))
            return bytes(v)

    def frame(self, k, s, off, n):
        if (k,s)==(-1,-1) and self.reader.order is None and (off,n)==(0,self.bank.idxsize):
            result = self.fetch(s,off,n)
        else:
            result = self.reader.take(k,s,off,n)
        self.bank.trace.append((self.bank.j,k,s,off,n))
        return result

    def begin(self, layer, chosen=None):
        b = self.bank
        keys = phase_keys(b.arm,layer,14,chosen,b.mask[layer*14:(layer+1)*14])
        self.reader.begin(b.index,keys)

    def finish(self):
        self.reader.finish()

    def close(self):
        self.buf.close()
