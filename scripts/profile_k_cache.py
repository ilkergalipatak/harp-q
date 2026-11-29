"""Instrument only the diagnostic processes; their synchronizing clocks are not benchmark clocks."""
import argparse
from pathlib import Path
from time import perf_counter_ns
from functools import partial
import torch
from run_k_cache import Resident,Monitor,run,wsl,GPU


class Instrumented(Resident):
    def __init__(self,*args,monitor,**kwargs):
        super().__init__(*args,**kwargs);monitor.engine=self
        self.reader.load=partial(self.reader.load,observe=self.read_segment)

    def reset(self):
        super().reset();self.phases=[]

    def read_segment(self,io,auth):
        self.current[0]+=io;self.current[1]+=auth

    def planes(self,name,depth):
        if not name.startswith('blk.'):return super().planes(name,depth)
        t=perf_counter_ns();ret=super().planes(name,depth);torch.cuda.synchronize()
        self.current[2]=perf_counter_ns()-t;return ret

    def matrix(self,name,depth,*args,**kwargs):
        t=perf_counter_ns();ret=super().matrix(name,depth,*args,**kwargs);torch.cuda.synchronize()
        self.current[3]=perf_counter_ns()-t;return ret

    def linear(self,name,x,arm):
        torch.cuda.synchronize();t=perf_counter_ns();self.current=[0]*5
        ret=super().linear(name,x,arm);torch.cuda.synchronize()
        self.current[4]=perf_counter_ns()-t;self.phases.append(self.current);return ret


class PhaseMonitor(Monitor):
    engine=None

    def scope(self):
        snap=super().scope()
        if self.engine is not None:snap['phases']=self.engine.phases.copy()
        return snap


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('parent','packs','cert','cal','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);p.add_argument('--gib',type=int,choices=(2,4),required=True)
    a=p.parse_args();a.mode='packed';a.row=0;a.extra=800;mon=PhaseMonitor(a.gib)
    factory=partial(Instrumented,ram={2:384,4:2304}[a.gib]*2**20,gpu=512*2**20,extra=800*2**20,monitor=mon)
    with wsl.gpu_lock(GPU):run(a,factory,mon)
