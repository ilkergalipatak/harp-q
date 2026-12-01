"""MB1 experiment. Compact inputs are authenticated before entering this codec."""
import ctypes as ct
import numpy as np


def geometry(r,c):
    if any(type(v)!=int or not 128<=v<=65536 or v%128 for v in (r,c)):
        raise ValueError('expected positive tile-aligned dimensions')
    w=r*c
    return w*34//128,4+w//64+w//8+40*(w//1024)


class MaskBaseCodec:
    def __init__(self,lib):
        self.lib=ct.CDLL(str(lib));p=ct.c_void_p;u=ct.c_uint;z=ct.c_size_t
        self.enc=self.lib.hq_mask_encode;self.enc.argtypes=[u,u,p,z,p,z,p];self.enc.restype=z
        self.dec=self.lib.hq_mask_decode;self.dec.argtypes=[u,u,p,z,p,z];self.dec.restype=ct.c_int

    def encode(self,stage,r,c):
        plain,head=geometry(r,c);inp=np.frombuffer(stage,'u1')
        if len(inp)!=plain:raise ValueError('wrong base length')
        out=np.empty((head+r*c//8+4)&~3,'u1');stats=np.empty(5,'u8')
        n=self.enc(r,c,inp.ctypes.data,len(inp),out.ctypes.data,len(out),stats.ctypes.data)
        if not n:raise ValueError('failed MB1 encode')
        return out[:n],dict(classes=stats[:4].tolist(),payload=int(stats[4]))

    def decode(self,wire,r,c):
        size,_=geometry(r,c);out=np.empty(size,'u1');inp=np.frombuffer(wire,'u1')
        if not self.dec(r,c,inp.ctypes.data,len(inp),out.ctypes.data,size):raise ValueError('invalid MB1 layout')
        return out
