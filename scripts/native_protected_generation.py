"""Independent gate/up control: unmodified Transformers MLP, native GGUF field expansion."""
import os
from pathlib import Path
import gguf
import numpy as np
import torch
from protected_rate import protected_step
from run_protected_jit import GG, QUOTAS, digest, native_weights
from screen_middle_purchase import calibration


class NativeEngine:
    def __init__(self, common, current, fit):
        g=Path(os.environ["G"])
        if digest(g)!=GG:
            raise ValueError("wrong native weights")
        self.ts={t.name:t for t in gguf.GGUFReader(str(g)).tensors}
        self.cent,self.flags=calibration(Path(os.environ["P"]))
        self.common,self.current,self.fit=common,current,fit
        self.pending=None

    def linear(self,name,x,prefix):
        layer=int(name.split(".")[2])
        p=self.current[0]
        if name.endswith(".gate_proj"):
            if self.pending is not None or x.shape!=(1,1,4096):
                raise ValueError("out-of-order native gate")
            if layer==0:
                self.left=list(QUOTAS)
            pairs,energy=[],[]
            for j in range(14):
                lo,hi=native_weights(self.ts,layer,j,self.cent[layer],self.flags[layer])
                def role_vectors(w):
                    g,u=w.reshape(8,2,128,4096).transpose(0,1).reshape(2,1024,4096)
                    return x.reshape(1,4096) @ g.T, x.reshape(1,4096) @ u.T
                low,high=role_vectors(lo),role_vectors(hi)
                energy.append((torch.nn.functional.silu(low[0])*low[1]).double().square().sum().item())
                pairs.append((low,high))
            mean=self.fit[1][layer]
            now=self.fit[0][layer]*np.divide(energy,mean,out=np.ones_like(mean),where=mean!=0)
            m=protected_step(now,self.fit[0][layer+2::2],self.left[layer%2])
            self.left[layer%2]-=int(m.sum())
            if (not np.array_equal(m,p.buyer.commit(layer,np.asarray([energy]))[0])
                    or layer==31 and any(self.left)):
                raise ValueError("native scalar and streaming budgets differ")
            roles=[pair[int(pick)] for pair,pick in zip(pairs,m,strict=True)]
            g,u=(torch.cat(values,dim=-1).view(1,1,14336) for values in zip(*roles,strict=True))
            self.pending=(layer,x,m,u)
            return g
        if name.endswith(".up_proj"):
            i,parent,_,u=self.pending
            if layer!=i or x is not parent:
                raise ValueError("unpaired original native MLP")
            return u
        if name.endswith(".down_proj"):
            i,parent,m,_=self.pending
            if layer!=i:
                raise ValueError("wrong original MLP product")
            p.record(i,parent,m,x)
            self.pending=None
        return self.common.linear(name,x,prefix)
