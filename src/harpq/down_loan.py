"""Single outstanding, authenticated loan of an already-allocated common scratch."""

def native_layers(candidates,external):
    """A projection must have exactly one read owner; select before the async submit."""
    if any(type(i)!=int or not 0<=i<32 for i in external) or len(set(external))!=len(external):
        raise ValueError('invalid external projection ownership')
    return tuple(sorted(set(candidates)-set(external)))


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

    def _validate(self,key):
        epoch,layer,name,offset,size,seal,gen=key
        if (epoch<0 or not epoch%9 or not 23<=layer<=31 or not name or not seal or offset<0 or size<=0
                or gen!=32*epoch+layer or gen<=self.last):raise ValueError('invalid common generation')

    def open(self,key):
        self.idle();self._validate(key)
        self.last=key[-1];self.key=key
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


class ColdDownLoan(DownLoan):
    """Exactly one visit per current cold layer; never borrow a decode grant."""
    def __init__(self,submit,fetch,storage,early,epoch):
        if epoch<0 or epoch%9:raise ValueError('not a cold epoch')
        super().__init__(submit,fetch,storage,early)
        self.epoch=epoch;self.last=epoch*32-1

    def _validate(self,key):
        epoch,l,name,off,n,seal,gen=key
        if (epoch!=self.epoch or not 0<=l<32 or gen!=self.last+1 or gen!=epoch*32+l
                or name!=f'model.layers.{l}.mlp.down_proj' or off<0 or off%4096 or n<=0 or n%4096
                or len(seal)!=64 or any(ch not in '0123456789abcdef' for ch in seal)):
            raise ValueError('invalid cold common generation')
