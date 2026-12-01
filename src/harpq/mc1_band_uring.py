"""Single-owner, read-only Linux queue for authenticated MBL1 body ranges."""
import ctypes as ct
import mmap
import os
from pathlib import Path


class Ring:
    def __init__(self,library,depth):
        if type(depth) is not int or depth not in (1,2,64):
            raise ValueError('unsupported MBL1 queue depth')
        self.lib=ct.CDLL(str(Path(library).resolve()))
        self.handle=ct.c_void_p()
        u,i,p=ct.c_uint,ct.c_int,ct.c_void_p
        self.lib.hq_mbl_ring_open.argtypes=[u,ct.POINTER(p)]
        self.lib.hq_mbl_ring_close.argtypes=[p]
        self.lib.hq_mbl_ring_read.argtypes=[p,i,ct.POINTER(ct.c_uint64),ct.POINTER(u),u,p,ct.c_uint64,
                                            ct.POINTER(ct.c_uint64),ct.POINTER(ct.c_uint64)]
        self.last=None
        self._check(self.lib.hq_mbl_ring_open(depth,ct.byref(self.handle)))

    @staticmethod
    def _check(rc):
        if rc:raise OSError(-rc,os.strerror(-rc))

    def read(self,fd,ranges):
        self.last=None
        if not self.handle or not 1<=len(ranges)<=224:
            raise ValueError('closed ring or invalid request count')
        end=0
        for off,n in ranges:
            if (type(off) is not int or type(n) is not int or off<12288 or off<=end or
                    off%4096 or n<=0 or n%4096 or off+n>12288+4096*14336//4):
                raise ValueError('expected maximal, disjoint MBL1 data extents')
            end=off+n
        count=len(ranges);sz=sum(n for _,n in ranges)
        offsets=(ct.c_uint64*count)(*(off for off,_ in ranges))
        lengths=(ct.c_uint*count)(*(n for _,n in ranges))
        bill=(ct.c_uint64*6)();trace=(ct.c_uint64*(3*count))()
        with mmap.mmap(-1,sz) as buf:
            addr=ct.addressof(ct.c_char.from_buffer(buf))
            self._check(self.lib.hq_mbl_ring_read(self.handle,fd,offsets,lengths,count,addr,sz,bill,trace))
            data=buf[:]
        self.last=dict(zip(('submit_calls','max_batch','sqes','wait_calls','cqes','bytes'),bill,strict=True))
        self.last['trace']=[trace[3*j:3*j+3] for j in range(count)]
        return data

    def close(self):
        if self.handle:
            self._check(self.lib.hq_mbl_ring_close(self.handle))
            self.handle=ct.c_void_p()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
