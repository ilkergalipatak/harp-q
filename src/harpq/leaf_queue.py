"""Checked Linux AIO batch for sorted 4 KiB HQLF page IDs, without overread."""
import ctypes as ct
import os
import numpy as np

class LeafQueue:
    def __init__(self,library,depth):
        self.lib=ct.CDLL(str(library));self.ctx=ct.c_uint64();self.depth=depth
        u=ct.c_uint64;i=ct.c_int;p=ct.c_void_p;q=ct.POINTER(u)
        self.lib.hq_leaf_queue_open.argtypes=[i,q];self.lib.hq_leaf_queue_close.argtypes=[q]
        self.lib.hq_leaf_reads.argtypes=[q,i,i,p,u,p,i,i,q]
        self._check(self.lib.hq_leaf_queue_open(depth,ct.byref(self.ctx)))

    @staticmethod
    def _check(rc):
        if rc:raise OSError(-rc,os.strerror(-rc))

    def read(self,fd,out,ids,pages):
        if (out.ndim!=1 or out.dtype!=np.uint8 or not out.flags.c_contiguous or not out.flags.writeable
                or out.ctypes.data%4096 or ids.ndim!=1 or ids.dtype!=np.int64 or not ids.flags.c_contiguous
                or not 0<len(ids)<=pages<=3584 or out.size!=len(ids)*4096 or ids[0]<0 or ids[-1]>=pages
                or np.any(ids[1:]<=ids[:-1])):raise ValueError("invalid aligned leaf request")
        bill=(ct.c_uint64*5)()
        self._check(self.lib.hq_leaf_reads(ct.byref(self.ctx),self.depth,fd,out.ctypes.data,out.size,
            ids.ctypes.data,len(ids),pages,bill))
        return list(bill)

    def close(self):self._check(self.lib.hq_leaf_queue_close(ct.byref(self.ctx)))
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
