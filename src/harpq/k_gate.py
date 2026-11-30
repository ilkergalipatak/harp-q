"""Shared-input FFN diagnostics. Inputs are authenticated split planes already in RAM."""
import ctypes as ct
import re
import numpy as np
from .k_anchor import WIDTH


def pair_keys(name,host):
    m=re.fullmatch(r"(blk\.\d+\.ffn_)(gate|up)\.weight",name)
    if not m:return ()
    keys=tuple(m[1]+role+".weight" for role in ("gate","up"))
    return keys if all(k in host for k in keys) else ()


class PairDot:
    def __init__(self,path):
        self.lib=ct.CDLL(str(path));self.fn=self.lib.hq_host_pair
        self.fn.argtypes=[ct.c_int]*2+[ct.POINTER(ct.c_int)]*2+[ct.POINTER(ct.c_void_p)]+[ct.c_void_p]*2
        self.fn.restype=ct.c_int

    def __call__(self,specs,rows,cols,x):
        if (len(specs)!=2 or not 0<rows<=65536 or not 0<cols<=16384 or cols%256 or
            x.dtype!=np.float32 or x.shape!=(cols,) or not x.flags.c_contiguous):raise ValueError("bad pair geometry")
        keep=[];ptr=[];kinds=[];depths=[]
        for k,parts in specs:
            widths=WIDTH.get(k,())
            if not 0<len(parts)<=len(widths):raise ValueError("invalid pair prefix")
            a=[np.frombuffer(p,"u1") for p in parts]
            if any(v.size!=rows*(cols//256)*w for v,w in zip(a,widths)):raise ValueError("invalid pair plane")
            keep.extend(a);ptr.extend([v.ctypes.data for v in a]+[None]*(3-len(a)))
            kinds.append(4 if k=="Q4_K" else 6);depths.append(len(parts))
        out=np.empty((2,rows),dtype="f")
        rc=self.fn(rows,cols,(ct.c_int*2)(*kinds),(ct.c_int*2)(*depths),(ct.c_void_p*6)(*ptr),
                   x.ctypes.data,out.ctypes.data)
        if rc:raise RuntimeError(f"native corrected pair failed: {rc}")
        return out
