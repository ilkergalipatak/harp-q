"""Opt-in: host dot only on completed, authenticated, existing RAM slots."""
import os
from time import monotonic_ns
import torch
from harpq.integrity import sha256_file
from harpq.ram_parents import HOST_LIB, eligible, operand_bill
from qhost_down import Host


class RamParents:
    def __init__(self,base,library):
        if sha256_file(library)!=HOST_LIB or os.environ.get('OMP_NUM_THREADS')!='8':
            raise ValueError('unregistered host kernel or OpenMP team')
        self.base=base; self.normal=base.linear; self.lib=Host(library).lib
        self.names={n for n,(tier,_,_) in base.slots.items() if eligible(n,tier,base.plan[n])}
        if not self.names:raise ValueError('no eligible RAM slot')
        self.x=torch.empty(max(base.index[n]['shape'][1] for n in self.names),dtype=torch.float32,pin_memory=True)
        self.y=torch.empty(max(base.index[n]['shape'][0] for n in self.names),dtype=torch.float32,pin_memory=True)
        self.valid={}; self.calls=[]
        base.linear=self.linear

    def dot(self,slot,r,c,d):
        if self.lib.hq_host_dot(slot.data_ptr(),slot.numel(),self.x.data_ptr(),c,self.y.data_ptr(),r,r,c,d):
            raise RuntimeError('host dot rejected its slot or operands')

    def linear(self,n,x,plan):
        if n not in self.names:return self.normal(n,x,plan)
        b=self.base; r,c=b.index[n]['shape']; tier,off,size=b.slots[n]; d=plan[n]
        if (not eligible(n,tier,d) or d!=b.plan[n] or x.dtype!=torch.float32 or
                x.device!=b.stream.device or torch.cuda.current_stream(x.device)!=b.stream
                or x.shape[0]!=1 or x.shape[-1]!=c):raise ValueError('wrong RAM-dot boundary')
        slot=b.pools['ram'][off:off+size]
        if n not in b.filled:
            # Cold computes with the stock GPU path. On a missing residual do
            # not repack a partial prefix into a slot for the requested depth.
            y=self.normal(n,x,plan)
            if n not in b.filled:return y
            if x.shape[1]!=16 or n in self.valid:raise ValueError('unexpected cold admission')
            t=monotonic_ns()
            if self.lib.hq_host_repack(b.host.data_ptr(),size,slot.data_ptr(),size,r,c,d):
                raise RuntimeError('host repack failed')
            repack=monotonic_ns()-t
            self.x[:c].copy_(x[0,-1]); self.dot(slot,r,c,d)
            ref=y[0,-1].detach().cpu().double(); delta=self.y[:r].double()-ref
            rel=float(delta.norm()/ref.norm().clamp_min(1e-30))
            scaled=float(delta.abs().max()/ref.abs().max().clamp_min(1))
            if not (rel<=1e-5 and scaled<=2e-4):raise ValueError(f'host qualification failed: {n} {rel} {scaled}')
            self.valid[n]=[size,repack,rel,scaled,c*4+r*4]
            return y
        if x.shape!=(1,1,c) or n not in self.valid:raise ValueError('unqualified warm slot')
        t=monotonic_ns(); self.x[:c].copy_(x.view(c),non_blocking=True); b.stream.synchronize()
        copied=monotonic_ns(); self.dot(slot,r,c,d); done=monotonic_ns()
        # Same stream: next D2H synchronizes before the pinned output is reused.
        y=self.y[:r].to(x.device,non_blocking=True).view(1,1,r)
        self.calls.append([n,size,*operand_bill(r,c),copied-t,done-copied])
        b.history.append((n,d,0,0)); b.sources.append('ram')
        return y
