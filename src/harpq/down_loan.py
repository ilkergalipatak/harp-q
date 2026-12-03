"""Single outstanding, authenticated loan of an already-allocated common scratch."""


def fence_upload(event):
    """Do not treat a host framework return as a device-completion receipt."""
    event.record()
    event.synchronize()
    if not event.query():raise RuntimeError('common upload event has not completed')


class DownLoan:
    def __init__(self,submit,fetch,storage,early):
        self.submit,self.fetch,self.storage,self.early=submit,fetch,storage,early
        self.key=self.future=self.view=None
        self.last=-1
        self.failed=False

    def idle(self):
        if self.failed or self.key is not None:raise ValueError('common scratch unavailable')

    def open(self,key):
        self.idle()
        epoch,layer,name,offset,size,seal,gen=key
        if (epoch<0 or not epoch%9 or not 23<=layer<=31 or not name or not seal or offset<0 or size<=0
                or gen!=32*epoch+layer or gen<=self.last):raise ValueError('invalid common generation')
        self.last=gen;self.key=key
        if self.early:self.future=self.submit(self.fetch,key)

    def borrow(self,key):
        if self.failed or self.key!=key or self.view is not None or self.key is None:
            self.failed=True;raise ValueError('stale or duplicate common loan')
        try:
            if self.future is None:self.future=self.submit(self.fetch,key)
            try:v=self.future.result()
            finally:self.future=None
            if not isinstance(v,memoryview) or v.obj is not self.storage or v.nbytes!=key[4]:
                raise ValueError('wrong common read buffer or size')
            self.view=v;return v
        except BaseException:
            self.failed=True;raise

    def release(self,key):
        if self.failed or self.key!=key or self.view is None:
            self.failed=True;raise ValueError('unowned common release')
        self.view.release()
        self.key=self.view=None

    def abort(self):
        self.failed=True
        try:
            if self.future is not None:self.future.result()
        finally:
            if self.view is not None:self.view.release()
            self.future=self.view=self.key=None
