"""Opt-in frame/consumer clock intersections; no per-frame device synchronization."""
from functools import partial
from k_host_device import HostResident


class StallResident(HostResident):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.reader.load=partial(self.reader.load,span=self.frame)
        self.ahead.load=self.reader.load
        self.ahead.observe=self.job

    def frame(self,*row):self.frames.append(row)
    def job(self,*row):self.jobs.append(row)

    def reset(self):
        super().reset()
        self.frames=[];self.jobs=[]

    def stats(self):
        return dict(super().stats(),frames=self.frames.copy(),jobs=self.jobs.copy(),
                    ahead=self.ahead.stats(),witness=self.reader.stats())
