"""One reader, at most two pending authenticated bundles from this dense token only."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor


class DenseWindow:
    def __init__(self,load):
        self.load=load
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="hqka-window")
        self.plan=None
        self.active=False
        self.pending=deque()

    def reset(self):
        if self.plan is not None:raise ValueError("incomplete token")

    def token(self,plan):
        self.reset()
        plan=tuple(plan)
        if len({n for n,d in plan})!=len(plan):raise ValueError("duplicate token projection")
        self.plan=plan
        self.sent=self.used=0
        self._fill()

    def _fill(self):
        while len(self.pending)<2 and self.sent<len(self.plan):
            self.pending.append(self.pool.submit(self.load,*self.plan[self.sent]))
            self.sent+=1

    def begin(self,required):
        if (self.plan is None or self.active or
                tuple(required)!=self.plan[self.used:self.used+len(required)]):
            raise ValueError("different block schedule")
        self.limit=self.used+len(required)
        self.active=True

    def take(self,name,depth):
        if not self.active or self.used>=self.limit or self.plan[self.used]!=(name,depth):
            raise ValueError("unexpected projected K prefix")
        result=self.pending[0].result()
        self.pending.popleft()
        self.used+=1
        self._fill()
        return result

    def end(self):
        if not self.active or self.used!=self.limit:raise ValueError("unfinished block")
        self.active=False

    def finish(self):
        if self.plan is None or self.active or self.used!=len(self.plan) or self.pending:
            raise ValueError("unfinished token")
        self.plan=None

    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
