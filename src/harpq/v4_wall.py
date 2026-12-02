"""Exclusive caller-thread time. Never add device-stream intervals to this partition."""
from collections import Counter
from time import monotonic_ns


class Wall:
    def __init__(self,clock=monotonic_ns):
        self.clock=clock;self.children=[];self.ns=Counter();self.calls=Counter()

    def wrap(self,key,fn):
        def timed(*args,**kwargs):
            self.children.append(0);start=self.clock()
            try:return fn(*args,**kwargs)
            finally:
                elapsed=self.clock()-start
                self.ns[key]+=elapsed-self.children.pop();self.calls[key]+=1
                if self.children:self.children[-1]+=elapsed
        return timed

    def finish(self,total):
        left=total-sum(self.ns.values())
        if self.children or left<0 or any(v<0 for v in self.ns.values()):raise ValueError('invalid nested clock')
        record={'calls':dict(self.calls),'ns':dict(self.ns,other=left)}
        self.ns.clear();self.calls.clear()
        return record
