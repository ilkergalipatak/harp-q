"""Profile the sealed two-tier host worker without replacing any reads, hashes or kernels."""
import ctypes
from contextlib import ExitStack
import json
import os
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

import torch
import paired_io
import run_packed_thin as packed
from run_thin_mistral import history
from certify_thin_common import GPU, gpu_lock


class Probe:
    def __init__(self, row, sink):
        self.row, self.sink, self.events = row, sink, None

    def wrap(self, name, fn):
        def observed(*args, **kwargs):
            if self.events is None:
                return fn(*args, **kwargs)
            a = monotonic_ns()
            value = fn(*args, **kwargs)
            b = monotonic_ns()
            size = value if name == "read" else 0
            self.events.append((name, a, b, size))
            return value
        return observed

    def begin(self, j):
        assert self.events is None
        self.events = []

    def finish(self, j, start, stop):
        events, self.events = self.events, None
        self.sink.write(json.dumps([self.row,j,start,stop,events],separators=(",",":"))+"\n")


def run(block):
    lib=ctypes.CDLL(str(Path(os.environ["SP"])/"trace.so"))
    started=False
    with open("cpu.jsonl","x",buffering=1) as sink:
        def observed(e,b,net,state,order,ids,old,**kwargs):
            nonlocal started
            if old["warm"]:
                return history(e,b,net,state,order,ids,old,**kwargs)
            if not started:
                assert lib.stream_start(b"gpu.tsv")==0, "CUPTI activities unavailable"
                started=True
            q=Probe(old["row"],sink)
            from_buffer=b.b._read.__globals__
            with ExitStack() as stk:
                stk.enter_context(patch.object(os,"preadv",q.wrap("read",os.preadv)))
                stk.enter_context(patch.dict(from_buffer,sha256=q.wrap("common_sha",from_buffer["sha256"])))
                stk.enter_context(patch.object(e.bank,"checked",q.wrap("check",e.bank.checked)))
                stk.enter_context(patch.object(e.bank,"crc",q.wrap("crc",e.bank.crc)))
                stk.enter_context(patch.object(paired_io,"hashlib",SimpleNamespace(
                    sha256=q.wrap("sha",paired_io.hashlib.sha256))))
                return history(e,b,net,state,order,ids,old,probe=q,**kwargs)
        with patch.object(packed,"history",observed):
            value=packed.run(block,True,True)
        assert started and lib.stream_stop()==0, "dropped/invalid device activities"
    with open("worker.json","x") as f:json.dump(value,f,sort_keys=True)


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("block",type=int,choices=(0,1))
    if not __debug__:raise RuntimeError("evidence requires assertions")
    with gpu_lock(GPU),torch.inference_mode(),torch.jit.optimized_execution(False):
        run(ap.parse_args().block)
