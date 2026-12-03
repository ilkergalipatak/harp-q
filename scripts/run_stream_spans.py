"""Profile the sealed two-tier host worker without replacing any reads, hashes or kernels."""
import ctypes
from contextlib import ExitStack
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import paired_io
import run_packed_thin as packed
from run_thin_mistral import history
from certify_thin_common import GPU, gpu_lock


try: from stream_spans import Probe  # staged, frozen WSL sources
except ModuleNotFoundError as exc:
    if exc.name!="stream_spans":raise
    from harpq.stream_spans import Probe


def run(block,*,optimized_panel=None):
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
                preadv=os.preadv
                if optimized_panel is None:
                    observe_read=q.wrap("read",preadv)
                else:
                    # These are the actual three direct-read file descriptors opened by the model.
                    names=("read_common","read_coupled","read_tail")
                    readers={fd:q.wrap(n,preadv) for fd,n in zip((b.b.fd,*e.bank.fd),names,strict=True)}
                    assert len(readers)==3
                    def observe_read(fd,*args,**kw):return readers[fd](fd,*args,**kw)
                stk.enter_context(patch.object(os,"preadv",observe_read))
                stk.enter_context(patch.dict(from_buffer,sha256=q.wrap("common_sha",from_buffer["sha256"])))
                if optimized_panel is None:  # Native CRC/SHA execute inside C++, not these callbacks.
                    observe_check=q.wrap("check",e.bank.checked)
                    stk.enter_context(patch.object(e.bank,"crc",q.wrap("crc",e.bank.crc)))
                    stk.enter_context(patch.object(paired_io,"hashlib",SimpleNamespace(
                        sha256=q.wrap("sha",paired_io.hashlib.sha256))))
                else:
                    validators={k:q.wrap(n,e.bank.checked) for k,n in enumerate(("check_base","check_mid","check_tail"))}
                    def observe_check(k,row):return validators[k](k,row)
                stk.enter_context(patch.object(e.bank,"checked",observe_check))
                return history(e,b,net,state,order,ids,old,probe=q,**kwargs)
        with patch.object(packed,"history",observed):
            if optimized_panel is None:
                value=packed.run(block,True,True)
            else:
                from run_lane_auth_clock import clock
                clock(block,2,panel=optimized_panel)  # emits worker.json on the measured C++ path
        assert started and lib.stream_stop()==0, "dropped/invalid device activities"
    if optimized_panel is None:
        with open("worker.json","x") as f:json.dump(value,f,sort_keys=True)


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("block",type=int,choices=(0,1))
    ap.add_argument("--optimized-panel",type=int,choices=range(4))
    if not __debug__:raise RuntimeError("evidence requires assertions")
    with gpu_lock(GPU),torch.inference_mode(),torch.jit.optimized_execution(False):
        a=ap.parse_args();run(a.block,optimized_panel=a.optimized_panel)
