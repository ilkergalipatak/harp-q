"""One outstanding CPU-only load for an already declared dense-block schedule."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns


class OneAhead:
    def __init__(self,load):
        self.load=load;self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="hqka-next")
        self.active=False;self.future=None;self.observe=None;self.reset()

    def reset(self):
        if self.active:raise ValueError("cannot reset an incomplete block")
        self.keys=[];self.work=self.hidden=self.wait=self.peak=0

    def _load(self,key):
        start=perf_counter_ns()
        parts,bill=self.load(*key)
        return parts,bill,start,perf_counter_ns()

    def _next(self):
        self.key=next(self.order,None)
        self.future=None if self.key is None else self.pool.submit(self._load,self.key)

    def begin(self,required):
        if self.active or len(required)!=len(set(required)):raise ValueError("invalid block schedule")
        self.order=iter(required);self.active=True;self._next()

    def take(self,name,depth):
        if not self.active or self.future is None or self.key!=(name,depth):
            raise ValueError("unexpected projected K prefix")
        await_start=perf_counter_ns()
        parts,bill,start,end=self.future.result()
        resume=perf_counter_ns()
        self.wait+=resume-await_start
        if self.observe is not None:self.observe(name,start,end,await_start,resume)
        self.work+=end-start;self.hidden+=max(0,min(await_start,end)-start)
        self.keys.append(name);self.peak=max(self.peak,sum(map(len,parts)))
        self._next()
        return parts,bill

    def end(self):
        if not self.active or self.future is not None:raise ValueError("incomplete block consumption")
        self.active=False

    def stats(self):
        return dict(jobs=len(self.keys),names=self.keys.copy(),work_ns=self.work,hidden_ns=self.hidden,
                    wait_ns=self.wait,peak_bundle=self.peak)

    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
