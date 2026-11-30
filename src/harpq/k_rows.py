"""Equal-byte native-row cache of already authenticated *complete* CPU weight planes."""
import ctypes
import numpy as np
from .k_anchor import WIDTH,split
from .k_host import HostDot


class NativeRows:
    def __init__(self,kind,rows,cols,raw):
        self.kind,self.rows,self.cols,self.raw=kind,rows,cols,raw
        self.nbytes=raw.nbytes
        self.raw.flags.writeable=False

    def __len__(self):return len(WIDTH[self.kind])

    def __getitem__(self,key):
        # An alternate prefill/depth request can still recover any exact progressive prefix.
        if not isinstance(key,slice) or key.start is not None or key.step is not None or not 1<=key.stop<=len(self):
            raise ValueError("expected a nonempty prefix")
        return split(self.kind,self.raw)[:key.stop]


class RowDot(HostDot):
    def __init__(self,path):
        super().__init__(path)
        ptr=ctypes.c_void_p;num=ctypes.c_int
        self.encode=self.lib.hq_rows_pack;self.encode.argtypes=[num]*3+[ptr]*4;self.encode.restype=num
        self.native=self.lib.hq_rows_dot;self.native.argtypes=[num]*3+[ptr]*3;self.native.restype=num

    def pack(self,kind,parts,rows,cols):
        widths=WIDTH[kind]
        if (not 0<rows<=65536 or not 0<cols<=16384 or cols%256 or
                len(parts)!=len(widths) or any(len(p)!=rows*(cols//256)*w for p,w in zip(parts,widths))):
            raise ValueError("only exact full resident planes are admitted")
        arr=np.empty((rows*(cols//256),sum(widths)),dtype="u1")
        source=[np.frombuffer(p,dtype="u1") for p in parts]
        argv=[p.ctypes.data for p in source]+[None]*(3-len(source))
        if self.encode(4 if kind=="Q4_K" else 6,rows,cols,*argv,arr.ctypes.data):
            raise ValueError("could not encode verified row cache")
        return NativeRows(kind,rows,cols,arr)

    def __call__(self,kind,parts,rows,cols,x,mode):
        if not isinstance(parts,NativeRows):return super().__call__(kind,parts,rows,cols,x,mode)
        if ((kind,rows,cols)!=(parts.kind,parts.rows,parts.cols) or mode!="q8x2" or
                x.shape!=(cols,) or x.dtype!=np.float32 or not x.flags.c_contiguous):
            raise ValueError("wrong native row geometry or input")
        result=np.empty(rows,"f")
        if self.native(4 if kind=="Q4_K" else 6,rows,cols,parts.raw.ctypes.data,x.ctypes.data,result.ctypes.data):
            raise ValueError("resident CPU dot failed")
        return result
