"""A single verified middle-stage loan from the active alternating slot."""


class MiddleTicket:
    def __init__(self,submit,verify,early):
        self.submit,self.verify,self.early=submit,verify,early
        self.live=self.future=None
        self.poisoned=False
        self.last=-1

    def boundary(self):
        if self.poisoned or self.live is not None:raise ValueError("undrained or poisoned middle proof")

    def open(self,key,buf):
        self.boundary()
        epoch,row,slot,generation,stage=key
        if (epoch<0 or row%8 or not 0<=row<3584 or slot!=row//8%2
                or generation!=448*epoch+row//8 or generation<=self.last or stage!=1):
            raise ValueError("wrong middle stage or slot generation")
        self.last=generation
        self.live=(key,buf)
        if self.early:self.future=self.submit(self.verify,key,buf)

    def take(self,key,buf):
        if self.poisoned or self.live is None or self.live[0]!=key or self.live[1] is not buf:
            self.poisoned=True
            raise ValueError("stale or substituted middle proof")
        try:
            if self.future is None:self.future=self.submit(self.verify,key,buf)
            self.future.result()
        except BaseException:
            self.poisoned=True
            raise
        finally:self.live=self.future=None

    def abort(self):
        self.poisoned=True
        try:
            if self.future is not None:self.future.result()
        finally:self.live=self.future=None
