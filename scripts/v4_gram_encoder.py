"""Offline CUDA assignment. Returned bodies are ordinary V4, not new runtime opcodes."""
import numpy as np
import torch
from harpq.v4_gram_up import energy,refine_group
from v4_device import encode_device


class Encoder:
    def __init__(self,gram,cb):
        self.g=torch.from_numpy(gram.copy()).cuda();self.cb=cb
        self.norm=(torch.matmul(self.g,cb.T)*cb.T).sum(1).contiguous()  # [coordinate,code]
        self.gram=gram

    def encode(self,x,stage,probe):
        g=64 if stage==0 else 128;rows,cols=x.shape;vsize=g//4;groups=cols//g
        raw,ordinary=encode_device(x,self.cb,stage);start=2*rows*groups
        raw_s=np.frombuffer(raw[:start],'<f2').reshape(rows,groups)
        raw_i=np.frombuffer(raw[start:],'u1').reshape(rows,cols//4)
        sc=torch.from_numpy(raw_s.copy()).cuda().float();ix=torch.from_numpy(raw_i.copy()).cuda().long()
        best_s=sc.clone();best_i=ix.clone()
        for j in range(0,rows,16):
            v=x[j:j+16].reshape(-1,cols//4,4);r=len(v)
            dots=2*(torch.einsum('rkd,kde->rke',v,self.g)@self.cb.T)
            norm=self.norm.expand(r,-1,-1);s=sc[j:j+r]
            def gather(tab,k):return tab.gather(2,k[:,:,None]).view(r,groups,vsize).sum(2)
            def objective(s,idx):return s*(s*gather(norm,idx)-gather(dots,idx))
            lowest=objective(s,ix[j:j+r])
            for _ in range(3):
                k=(dots-s.repeat_interleave(vsize,1)[:,:,None]*norm).argmax(2)
                s=(.5*gather(dots,k)/gather(norm,k).clamp_min(1e-30)).clamp(0,65504).half().float()
                val=objective(s,k);take=val<lowest
                best_s[j:j+r]=torch.where(take,s,best_s[j:j+r])
                best_i[j:j+r]=torch.where(take.repeat_interleave(vsize,1),k,best_i[j:j+r])
                lowest=torch.minimum(lowest,val)
        out=(best_s.half().cpu().numpy().tobytes()+best_i.byte().cpu().numpy().tobytes())
        term=(self.cb[best_i].reshape(rows,groups,g)*best_s[:,:,None]).reshape_as(x)
        receipt=None
        if probe:
            # First and last real scale groups: direct FP64 enumeration independent of the GPU algebra.
            cv=self.cb.cpu().numpy();checks=[]
            for j,col in ((0,0),(rows-1,groups-1)):
                a=col*vsize;v=x[j,col*g:(col+1)*g].reshape(-1,4).cpu().numpy();gm=self.gram[a:a+vsize]
                s0,k0=raw_s[j,col],raw_i[j,a:a+vsize]
                ss,kk=refine_group(v,gm,cv,s0,k0);ref=energy(v-float(ss)*cv[kk],gm)
                err=energy(v-term[j,col*g:(col+1)*g].reshape(-1,4).cpu().numpy(),gm)
                old=energy(v-float(s0)*cv[k0],gm)
                if abs(err-ref)>max(1e-10,ref*2e-4) or err>old+max(1e-10,old*2e-5):
                    raise ValueError('independent metric assignment mismatch')
                checks.append([old,ref,err])
            receipt=checks
        return out,term,receipt
