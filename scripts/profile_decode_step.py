"""Profile only position 4 of the unmodified G23 worker; no saved tensors or future masks."""
from collections import Counter
from contextlib import ExitStack
import cProfile
from functools import wraps
import json
import os
from pathlib import Path
import pstats
import runpy
import sys
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch


class Ledger:
    def __init__(self, clock=perf_counter_ns):
        self.clock, self.children = clock, []
        self.exclusive, self.count = Counter(), Counter()

    def call(self, label, fn, *args, **kw):
        self.children.append(0)
        t=self.clock()
        try:
            return fn(*args,**kw)
        finally:
            elapsed=self.clock()-t
            self.exclusive[label]+=elapsed-self.children.pop()
            self.count[label]+=1
            if self.children:
                self.children[-1]+=elapsed

    def wrap(self, label, fn):
        @wraps(fn)
        def wrapped(*args,**kw):
            return self.call(label,fn,*args,**kw)
        return wrapped


def bind_fetch(stack, monitor, ledger):
    # PhaseReader retained the bound method at construction; index reads use the instance.
    wrapped=ledger.wrap("gate file read and copy",monitor.fetch)
    stack.enter_context(patch.object(monitor,"fetch",wrapped))
    stack.enter_context(patch.object(monitor.reader,"fetch",wrapped))


def measure(step,pos,token,out):
    import run_protected_jit as gates
    import run_online_lease as graph
    g=step.__globals__
    captures=dict(zip(step.__code__.co_freevars,step.__closure__,strict=True))
    bank=type(captures["b"].cell_contents)
    t=Ledger()
    phases=[
        (g["PaidMLP"],"forward","gate orchestration and energy"),
        (g["Purchase"],"record","layer witnesses"),
        (gates.Bank,"body","gate frame and wire checks"),
        (gates,"decode_parent","parent unpack"),
        (gates,"decode_mid","middle unpack"),
        (gates,"checked","reconstruction checksum"),
        (gates,"device","gate upload"),
        (gates,"expand","gate expand dispatch or wait"),
        (gates,"product","gate product dispatch or wait"),
        (gates.LayerBuyer,"commit","purchase policy"),
        (graph.Engine,"linear","common linear dispatch or wait"),
        (graph.original.HostProjections,"__getitem__","common lookup and expansion"),
        (graph.original.HostProjections,"_upload","common upload"),
        (bank,"read","common file acquisition"),
        (graph.original.Vocab,"forward","embedding and output head")]
    with ExitStack() as stack:
        bind_fetch(stack,captures["monitor"].cell_contents,t)
        for obj,name,label in phases:
            stack.enter_context(patch.object(obj,name,t.wrap(label,getattr(obj,name))))
        stack.enter_context(patch.dict(g,{"history":t.wrap("KV witness",g["history"])}))
        prof=cProfile.Profile()
        cpu=process_time_ns()
        top=prof.runcall(t.call,"other",step,pos,token)
        cpu=process_time_ns()-cpu
    if (t.children or min(t.exclusive.values())<0 or t.count["gate file read and copy"]!=890
            or t.count["parent unpack"]!=448 or t.count["middle unpack"]!=357
            or t.count["gate upload"]!=889 or t.count["gate product dispatch or wait"]!=665):
        raise ValueError("broken exclusive timer stack")
    stats=pstats.Stats(prof).stats
    hottest=sorted(((v[2],v[3],v[1],Path(f).name,line,name) for (f,line,name),v in stats.items()),reverse=True)
    with (out/"profile.json").open("x") as f:
        json.dump(dict(pos=pos,input=token,top=top,wall_ns=sum(t.exclusive.values()),cpu_ns=cpu,
                       exclusive_ns=t.exclusive,calls=t.count,
                       hot_self_s=[list(v) for v in hottest[:40]]),f,sort_keys=True,allow_nan=False)
    return top


if __name__=="__main__":
    import protected_generation
    normal=protected_generation.greedy
    out=Path(os.environ["OUT"])
    target=Path(sys.argv[1]).resolve(strict=True)
    def observed(prompt,limit,step):
        return normal(prompt,limit,lambda pos,token:
                      measure(step,pos,token,out) if pos==4 else step(pos,token))
    if os.environ["HARPQ_LIVE_IO"]!="single" or not __debug__:
        raise ValueError("single-frame reference and active assertions required")
    with patch.object(protected_generation,"greedy",observed):
        sys.argv=[str(target),"split"]
        runpy.run_path(str(target),run_name="__main__")
