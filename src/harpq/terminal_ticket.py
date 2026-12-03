"""One authenticated terminal extent, owned until its upload is complete."""
from dataclasses import dataclass


@dataclass(frozen=True,slots=True)
class Stamp:
    epoch:int
    layer:int
    row:int
    off:int
    size:int
    seals:bytes


class Ticket:
    def __init__(self,submit,read,early):
        self.submit,self.read,self.early=submit,read,early
        self.key=self.future=self.body=None
        self.last=-1;self.failed=False

    def idle(self):
        if self.failed or self.key is not None:raise ValueError('terminal slot unavailable')

    def open(self,k):
        self.idle()
        if (k.epoch<0 or not 0<=k.layer<32 or k.layer%2 or k.row//112!=k.layer
                or k.row%8 or k.off!=k.row*122880 or k.size!=983040
                or type(k.seals)!=bytes or len(k.seals)!=768 or 3584*k.epoch+k.row<=self.last):
            raise ValueError('bad terminal admission')
        self.key=k;self.last=3584*k.epoch+k.row
        if self.early:self.future=self.submit(self.read,k)

    def join(self,k):
        if self.failed or self.key is None or self.key!=k or self.body is not None:
            self.failed=True;raise ValueError('wrong terminal generation or duplicate join')
        try:
            if self.future is None:self.future=self.submit(self.read,k)
            try:echo,body=self.future.result()
            finally:self.future=None
            if echo!=k or type(body)!=bytearray or len(body)!=k.size:
                raise ValueError('unverified terminal payload or identity')
            self.body=body;return body
        except BaseException:
            self.failed=True;raise

    def release(self,k):
        if self.failed or self.key!=k or self.body is None:
            self.failed=True;raise ValueError('wrong terminal release')
        self.key=self.body=None

    def abort(self):
        self.failed=True
        try:
            if self.future is not None:self.future.result()
        finally:self.key=self.body=self.future=None


def group_seals(mid,tail,row):
    """Return the eight verified base/middle/terminal digest triples from the pinned indexes."""
    out=[]
    if len(mid)!=3584*104 or len(tail)!=3584*68 or row%8 or not 0<=row<=3576:
        raise ValueError('invalid index or group')
    for i in range(row,row+8):
        m=mid[104*i:104*(i+1)];t=tail[68*i:68*(i+1)]
        if m[8:40]!=m[72:104] or t[36:68]!=m[40:72]:raise ValueError('terminal parent digest mismatch')
        out.extend((m[8:40],m[40:72],t[4:36]))
    return b''.join(out)
