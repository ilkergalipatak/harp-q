"""Opt-in instrumentation of original sequential worker only; never used for A/B timing."""
import cProfile
from pathlib import Path
import pstats
from time import monotonic_ns
import torch
from harpq.anchor_phase import summarize


class StepProbe:
    def __init__(self,engine):
        self.engine=engine;self.original=engine.op;self.steps=[]

    def start(self):
        self.events=[];self.profile=cProfile.Profile()
        def fused(*args):
            before=torch.cuda.Event(enable_timing=True);after=torch.cuda.Event(enable_timing=True)
            before.record();y=self.original(*args);after.record()
            self.events.append((before,after))
            return y
        torch.cuda.synchronize();self.engine.op=fused
        self.t=monotonic_ns();self.profile.enable()

    def stop(self):
        torch.cuda.synchronize();self.profile.disable();span=monotonic_ns()-self.t
        self.engine.op=self.original
        rows=[[Path(f).name,n,count,round(selftime*1e9),round(total*1e9)]
              for (f,line,n),(_,count,selftime,total,_) in pstats.Stats(self.profile).stats.items()]
        cuda=[round(a.elapsed_time(b)*1e6) for a,b in self.events]
        self.steps.append(dict(phases=summarize(rows,span,cuda),cuda_ns=cuda,rows=rows))
