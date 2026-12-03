"""One outstanding mandatory read, never crossing a layer/forward boundary."""


class PairPipeline:
    def __init__(self,submit,fetch,size,*,groups,layers,ahead):
        if any(type(v)!=int or v<=0 for v in (size,groups,layers)) or type(ahead)!=bool:
            raise ValueError("invalid pipeline geometry")
        self.submit,self.fetch,self.size=submit,fetch,size
        self.groups,self.layers,self.ahead=groups,layers,ahead
        self.pending=None
        self.index=self.prefetched=0
        self.failed=False

    def take(self,row):
        i=self.index
        if self.failed or row!=8*i or i>=self.groups*self.layers:
            raise ValueError("group requested outside its declared traversal")
        slot=i%2
        try:
            if self.pending is None:
                job=self.submit(self.fetch,row,slot)
            else:
                expected,job=self.pending
                if expected!=row:raise ValueError("future belongs to another group")
                self.pending=None
            if job.result()!=self.size:raise OSError("short direct coupled-group read")
            self.index+=1
            if self.ahead and self.index%self.groups:
                self.pending=(row+8,self.submit(self.fetch,row+8,1-slot))
                self.prefetched+=1
            return slot
        except BaseException:
            self.failed=True
            raise

    def finish(self):
        if self.failed or self.pending is not None or self.index!=self.groups*self.layers:
            raise ValueError("incomplete or poisoned forward")
        result=self.index,self.prefetched
        self.index=self.prefetched=0
        return result

    def drain(self):
        """On abort, join a speculative read before releasing either buffer."""
        self.failed=True
        if self.pending is not None:
            _,job=self.pending
            self.pending=None
            if job.result()!=self.size:raise OSError("short outstanding read on teardown")
