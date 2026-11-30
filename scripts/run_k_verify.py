"""Dedicated measured or clock-free full-K decode with unchanged final RAM/GPU placement."""
import argparse
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import torch
from harpq.integrity import sha256_file
from k_fused_device import FusedResident
from run_k_fused import PathMonitor, run, wsl, GPU


class Profiled(FusedResident):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        def measure(label,fn,sync=False):
            def wrapper(*args):
                start=perf_counter_ns()
                v=fn(*args)
                if sync:torch.cuda.synchronize()
                self.times[label]+=perf_counter_ns()-start
                return v
            return wrapper
        self.reader.load=partial(self.reader.load,observe=self.read_clocks)
        self.reader.checksum=measure("crc",self.reader.checksum)
        self.reader._header=measure("header",self.reader._header)
        self.reader._frame_sha=measure("frame",self.reader._frame_sha)
        self.host_plane=measure("host",self.host_plane)
        self.device_plane=measure("h2d",self.device_plane,True)
        self.project=measure("project",self.project,True)

    def reset(self):
        super().reset()
        self.times=dict.fromkeys(("read","auth","crc","header","frame","host","h2d","project"),0)

    def linear(self,*args):
        torch.cuda.synchronize()
        return super().linear(*args)

    def read_clocks(self,io,auth):
        self.times["read"]+=io
        self.times["auth"]+=auth


class VerifyMonitor(PathMonitor):
    def scope(self):
        s=super().scope()
        if self.engine is not None:
            s["arm"]=self.arm
            if self.arm=="profile":s["clocks"]=self.engine.times.copy()
            if hasattr(self.engine.reader,"stats"):s["verify"]=self.engine.reader.stats()
            if hasattr(self.engine,"ahead"):s["ahead"]=self.engine.ahead.stats()
        return s


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ('parent','packs','cert','cal','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);p.add_argument('--kernel',type=Path,required=True)
    p.add_argument('--arm',choices=('serial','profile','chunks','ahead'),required=True)
    p.add_argument('--chunk-base',action='store_true',help='use accepted chunk verifier on the lookahead arm')
    p.add_argument('--long',action='store_true')
    p.add_argument('--row',type=int,choices=(0,1),required=True)
    p.add_argument('--gib',type=int,choices=(2,4),required=True)
    a=p.parse_args();a.mode='packed';a.extra=800;a.horizon=32 if a.long else 4
    mon=VerifyMonitor(a.gib);mon.digest=sha256_file(a.kernel);mon.arm=a.arm
    def factory(*args):
        klass=Profiled if a.arm=='profile' else FusedResident
        if a.arm=='ahead':
            from k_lookahead_device import AheadResident
            klass=AheadResident
        use_chunks=a.arm=='chunks' or (a.arm=='ahead' and a.chunk_base)
        reader={}
        if use_chunks:
            from harpq.k_witness import WitnessReader
            reader['reader_type']=WitnessReader
        mon.engine=klass(*args,library=a.kernel,ram={2:384,4:2304}[a.gib]*2**20,
                         gpu=512*2**20,extra=800*2**20,tail_ram=512*2**20,**reader)
        if use_chunks:
            mon.engine.reader.select(mon.engine.reader.index.keys()-mon.engine.slots.keys())
        return mon.engine
    try:
        with wsl.gpu_lock(GPU):run(a,factory,mon)
    finally:
        if mon.engine is not None:
            if hasattr(mon.engine,'ahead'):mon.engine.ahead.close()
            if hasattr(mon.engine.reader,'close'):mon.engine.reader.close()
