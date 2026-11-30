"""Authenticated aligned HQKA reads and nested, demand-filled placement for one immutable model."""
import os
import stat
from time import perf_counter_ns
from fractions import Fraction
from hashlib import sha256
import numpy as np
from .k_anchor import WIDTH,layout,header
from .integrity import crc32c


def allocate(costs,ram,gpu,extra,*,tail_ram=0):
    if (any(type(x)!=int or x<0 for x in (ram,gpu,extra,tail_ram)) or
            any(type(f)!=int or type(b)!=int or not f>=b>0 for f,b in costs.values())):
        raise ValueError('invalid packet capacity or cost')
    order=sorted(costs,key=lambda n:(-Fraction(*costs[n]),n));slots={}
    for tier,room in [('ram',ram),('gpu',gpu),('gpu',extra),('ram',tail_ram)]:
        for n in order:
            b=costs[n][1]
            if n not in slots and b<=room:
                slots[n]=tier;room-=b
    return slots


def cost(name,m):
    sizes=[layout(name,m['kind'],*m['shape'],i) for i in range(len(WIDTH[m['kind']]))]
    if [s[1] for s in sizes]!=m['size'] or len(m['sha'])!=len(sizes):raise ValueError('bad manifest')
    return sum(f for _,f in sizes),sum(b for b,_ in sizes)


class StageReader:
    """Single owner, one page-aligned workspace; no fallback when direct I/O was requested."""
    def __init__(self,root,index,*,direct=True,checksum=crc32c):
        if direct and not hasattr(os,'O_DIRECT'):raise OSError('O_DIRECT unavailable')
        for n,m in index.items():cost(n,m)
        cap=max(max(m['size']) for m in index.values());raw=np.empty(cap+4095,dtype='u1');off=-raw.ctypes.data%4096
        self.buf=memoryview(raw[off:off+cap]);self.root=root;self.index=index
        self.flags=os.O_RDONLY|os.O_NOFOLLOW|(os.O_DIRECT if direct else 0);self.checksum=checksum

    def _header(self,name,m,i,body,parent):
        return header(name,m['kind'],*m['shape'],i,body,parent,self.checksum)

    @staticmethod
    def _frame_sha(raw):
        return sha256(raw).digest()

    def verify(self,name,i,size,raw,parent):
        m=self.index[name]
        body=bytes(raw[4096:4096+size]);h=self._header(name,m,i,body,parent)
        digest=self._frame_sha(raw)
        return self.accept(m,i,size,raw,body,h,digest)

    @staticmethod
    def accept(m,i,size,raw,body,h,digest):
        if (raw[:4096]!=h.ljust(4096,b'\0') or any(raw[4096+size:]) or digest.hex()!=m['sha'][i]):
            raise ValueError('invalid frame identity, checksum or dependency')
        return body,digest

    def _read_frame(self,stream,name,i,size,raw):
        if stream.readinto(raw)!=len(raw):raise ValueError('short read or wrong frame size')
        return self.verify

    def load(self,name,depth,*,observe=None,span=None):
        m=self.index[name];kind=m['kind'];r,c=m['shape'];parent=bytes(32);parts=[];bill=0
        timed = observe is not None or span is not None
        if type(depth)!=int or not 1<=depth<=len(WIDTH[kind]):raise ValueError('invalid prefix')
        for i in range(depth):
            size,total=layout(name,kind,r,c,i);raw=self.buf[:total]
            if timed:t0=perf_counter_ns()
            try:fd=os.open(self.root/f'{name}.{i}',self.flags)
            except FileNotFoundError:
                if not i:raise
                break
            with os.fdopen(fd,'rb',buffering=0) as f:
                s=os.fstat(fd)
                if not stat.S_ISREG(s.st_mode) or s.st_size!=total:
                    raise ValueError('short read or wrong frame size')
                verify=self._read_frame(f,name,i,size,raw)
            if timed:t1=perf_counter_ns()
            body,digest=verify(name,i,size,raw,parent)
            parts.append(body);bill+=total;parent=digest
            if timed:
                t2=perf_counter_ns()
                if observe is not None:observe(t1-t0,t2-t1)
                if span is not None:span(name,i,total,t0,t1,t2)
        return parts,bill
