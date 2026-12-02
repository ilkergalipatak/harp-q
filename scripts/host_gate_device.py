"""Serve verified, complete W4 gates in their existing RAM slots, width one only."""
import ctypes as ct
import torch
from harpq.host_gate_placement import BODY, HOST_LIB
from harpq.integrity import sha256_file


class WarmGate:
    def __init__(self, engine, names, arm, library):
        if arm not in ('cpu','gpu') or sha256_file(library)!=HOST_LIB:
            raise ValueError('wrong host-gate treatment')
        self.x=torch.empty(4096,dtype=torch.float32,pin_memory=True)
        self.y=torch.empty(14336,dtype=torch.float32,pin_memory=True)
        self.names=frozenset(names)
        self.arm=arm
        self.calls=0
        self.engine=engine
        self.normal=engine.linear
        self.op=ct.CDLL(str(library)).hq_b1_host_gate
        self.op.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]
        self.op.restype=ct.c_int
        engine.linear=self.linear

    def linear(self,n,x,plan):
        e=self.engine
        if self.arm=='gpu' or n not in self.names or n not in e.filled:
            return self.normal(n,x,plan)
        tier,off,size=e.slots[n]
        if ((tier,size,plan[n],e.plan[n])!=('ram',BODY,2,2) or x.shape!=(1,1,4096)
                or x.dtype!=torch.float32 or x.device!=e.stream.device or
                torch.cuda.current_stream(x.device)!=e.stream):
            raise ValueError('wrong gate state, prefix, stream or operand')
        self.x.copy_(x[0,0],non_blocking=True)
        e.stream.synchronize()  # Also fences reuse of the preceding host output.
        if self.op(e.pools['ram'][off:off+size].data_ptr(),size,self.x.data_ptr(),
                   self.y.data_ptr(),14336,4096,8):
            raise RuntimeError('host W4 gate rejected its authenticated slot')
        y=self.y.to(x.device,non_blocking=True).view(1,1,14336)
        i=int(n.split('.')[2])
        e.gate=torch.nn.functional.silu(y).index_select(-1,e.maps[i][0])
        e.history.append((n,2,0,0));e.sources.append('ram');self.calls+=1
        return y
