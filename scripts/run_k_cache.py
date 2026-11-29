"""Actual Linux I/O and cgroup observations, GPU-ready token clock, shared-history windows."""
import argparse,os
from pathlib import Path
from functools import partial
from k_cache_device import Resident
from run_k_aux_memory import run,GPU,wsl


class Monitor:
    def __init__(self,gib):
        self.pid=os.getpid();line=Path('/proc/self/cgroup').read_text().strip()
        if not line.startswith('0::/'):raise ValueError('cgroup v2 required')
        self.path=Path('/sys/fs/cgroup')/line[3:].lstrip('/')
        self.limit=gib*2**30
        if not self.path.name.endswith('.scope') or self.pid not in map(int,(self.path/'cgroup.procs').read_text().split()):
            raise ValueError('not inside the scoped client')
        self.scope()

    def scope(self):
        def f(n):return int((self.path/n).read_text())
        if f('memory.max')!=self.limit or f('memory.swap.max')!=0:raise ValueError('missing hard host/swap limit')
        events={k:int(v) for k,v in (s.split() for s in (self.path/'memory.events').read_text().splitlines())}
        return dict(limit=self.limit,peak=f('memory.peak'),current=f('memory.current'),swap=f('memory.swap.current'),events=events)

    @staticmethod
    def read_bytes():
        return int(dict(s.split(':') for s in Path('/proc/self/io').read_text().splitlines())['read_bytes'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('parent','packs','cert','cal','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);p.add_argument('--gib',type=int,choices=(2,4),required=True)
    p.add_argument('--row',type=int,choices=(0,1),required=True);p.add_argument('--extra',type=int,choices=(0,800),required=True)
    p.add_argument('--tail-ram',type=int,choices=(0,512),default=0);a=p.parse_args();a.mode='packed'
    factory=partial(Resident,ram={2:384,4:2304}[a.gib]*2**20,gpu=512*2**20,extra=a.extra*2**20,tail_ram=a.tail_ram*2**20)
    with wsl.gpu_lock(GPU):run(a,factory,Monitor(a.gib))
