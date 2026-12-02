"""One live conditional role per batch; no lookahead, padding reads, or full model map."""
import ctypes as ct
import errno
from hashlib import sha256
import mmap
import os
import stat
from harpq.channel_bands import LEAF
from harpq.integrity import sha256_file
from harpq.mc1_band_uring import Ring
from replay_channel_bands import DirectGeometryError,ShortExtentError,direct

LIB='35dfa7f15376d1d31f49305e7748863e8ba2425d14742a6268f06e0a72b5846e'


class RoleRing(Ring):
    def __init__(self,lib):
        if sha256_file(lib)!=LIB:raise ValueError('wrong V4 queue build')
        self._open_role(lib)

    def _open_role(self,lib):
        super().__init__(lib,64)
        self.op=self.lib.hq_v4_role_read;self.op.argtypes=self.lib.hq_mbl_ring_read.argtypes
        self.slab=mmap.mmap(-1,72*LEAF);self.fds={};self.pending={};self.log=[]

    def prepare(self,path,ranges):
        if self.pending:raise RuntimeError('unconsumed range in previous V4 role')
        self.path=path;self.error=None;self.retry=False
        count=len(ranges);bill=(ct.c_uint64*6)();trace=(ct.c_uint64*(3*count))()
        offset=0
        for key in ranges:
            self.pending[key]=offset;offset+=key[1]
        if count:
            try:
                if path not in self.fds:self.fds[path]=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT)
                fd=self.fds[path];st=os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size!=448*LEAF:raise DirectGeometryError('V4 joint geometry')
                off=(ct.c_uint64*count)(*(i for i,_ in ranges));lens=(ct.c_uint*count)(*(n for _,n in ranges))
                self._check(self.op(self.handle,fd,off,lens,count,ct.addressof(ct.c_char.from_buffer(self.slab)),
                                    offset,bill,trace))
                if (bill[2]!=bill[4] or bill[4]!=count or bill[5]!=offset or
                    any(tuple(trace[3*i:3*i+3])!=(off,n,n) for i,(off,n) in enumerate(ranges))):
                    raise RuntimeError('incomplete V4 completion receipt')
            except (FileNotFoundError,DirectGeometryError) as exc:self.error=exc
            except OSError as exc:
                # The ring drains submitted writes before returning an I/O error.
                # Isolate failed extents using the serial validated path; never use a partial slab.
                if exc.errno!=errno.EIO:raise
                self.retry=True
        self.log.append([list(bill),sha256(bytes(trace)).hexdigest(),self.retry or self.error is not None])

    def take(self,path,off,n,total):
        if path!=self.path or total!=448*LEAF:raise RuntimeError('crossed V4 role')
        start=self.pending.pop((off,n))
        if self.error:raise self.error
        if self.retry:
            try:return direct(path,off,n,total)
            except OSError as exc:
                if exc.errno!=errno.EIO:raise
                raise ShortExtentError('optional extent unreadable on serial retry') from exc
        return self.slab[start:start+n],n

    def close(self):
        try:super().close()
        finally:
            for fd in self.fds.values():os.close(fd)
            self.fds.clear();self.slab.close()
