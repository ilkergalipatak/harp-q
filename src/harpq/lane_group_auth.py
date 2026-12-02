"""Bind an opt-in native verifier; an unauthenticated byte never becomes an output."""
import ctypes as C


class GroupAuth:
    def __init__(self, library, workers, crc, sha):
        if type(workers)!=int or workers not in (1,2):
            raise ValueError("expected one or two verifier workers")
        self.workers,self.crc,self.sha=workers,crc,sha
        self.lib=C.CDLL(str(library))
        self.check=self.lib.hq_lane_group
        self.check.argtypes=[C.c_int,C.c_void_p,C.c_size_t,C.c_char_p,C.c_size_t,
                             C.c_char_p,C.c_size_t,C.c_int,C.c_int,C.c_void_p,C.c_void_p]
        self.check.restype=C.c_int

    def verify(self,stage,buffer,mid,tail,row):
        if type(stage)!=int or stage not in (0,1,2) or type(row)!=int or not 0<=row<=3576 or row%8:
            raise ValueError("invalid packet group")
        head=C.c_ubyte.from_buffer(buffer)
        if self.check(stage,C.byref(head),len(buffer),mid,len(mid),tail,len(tail),
                      row,self.workers,self.crc,self.sha)!=0:
            raise ValueError("packet group failed extent, CRC, SHA or dependency check")
