"""Read comparator and predeclared worker-count screen for x86-64 Linux."""
import ctypes
import numpy as np


def order():
    names=("read8","dot8","dot16","read16")
    rotations=[names[i:]+names[:i] for i in range(4)]
    return rotations+[tuple(reversed(r)) for r in reversed(rotations)]


def qualify(base,new):
    a,b=np.array(base),np.array(new)
    if a.shape!=(8,) or b.shape!=a.shape or not np.isfinite([a,b]).all() or min(a.min(),b.min())<=0:
        raise ValueError("eight paired positive sweeps required")
    return bool((b<a).all() and b.mean()<=.8*a.mean() and np.quantile(b,.95)<=1.05*np.quantile(a,.95))


def scanner(path):
    lib=ctypes.CDLL(str(path));fn=lib.hq_scan
    fn.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.POINTER(ctypes.c_uint64)]
    fn.restype=ctypes.c_int
    def scan(data,n):
        if data.dtype!=np.uint8 or not data.flags.c_contiguous:raise ValueError("continuous bytes required")
        out=ctypes.c_uint64()
        team=fn(data.ctypes.data,data.nbytes,n,ctypes.byref(out))
        if team!=n:raise ValueError("worker count mismatch")
        return out.value,team
    return scan
