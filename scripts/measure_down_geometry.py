"""Blind matched-input counterfactuals on two unmodified, reproducible Mistral carriers."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.down_geometry import FIELDS
from harpq.mistral_spec import SHARDS
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_trellis_roles import mixed

CARRIERS=('v4-v4','v4-tc')


def instrument(a,st):
    class Measure(mixed(a,CARRIERS)):
        def __init__(self):
            super().__init__();self.by=original(st,a.model)
            self.extra_receipt.update(geometry='matched-down-v1',fields=list(FIELDS),suffix=[16,64],
                                      bf16_shards={k:h for k,(_,h) in SHARDS.items()})
        def load(self,n,m,root,crc,fit):
            super().load(n,m,root,crc,fit)
            if n.endswith('.mlp.down_proj'):
                key=n+'.weight';raw=self.by[key].get_tensor(key)
                if raw.dtype!=torch.bfloat16 or tuple(raw.shape)!=(4096,14336):raise ValueError('wrong gold')
                self.gold=raw.cuda().float()
        def linear(self,n,x,arm):
            y=super().linear(n,x,arm)
            if not n.endswith('.mlp.down_proj'):return y
            i=int(n.split('.')[2]);base=f'L{i:02d}_{arm}_'
            z=x[:,16:].contiguous();m1=self.m[60][:,16:];m2=self.m[12][:,16:]
            if (torch.any(m2&~m1) or torch.any(m1.sum(-1)!=60*128) or torch.any(m2.sum(-1)!=12*128)):
                raise ValueError('wrong applied masks')
            zz=[z*~m1,z*(m1&~m2),z*m2];gold=linear(z,self.gold)
            window=lambda a:a.double().reshape(64,-1).sum(1)
            energy=lambda a:window(a.double().square())
            for codec,e in [('v4',self),('tc',self.alt)]:
                w=e.weights[n];key=base+codec+'_';errors=[];uniform=[];diag=[]
                weight=[];fp=[];sel=torch.arange(i%17,4096,257,device=x.device)
                for j,input_part in enumerate(zz):
                    delta=w[j]-self.gold
                    partial=linear(input_part,delta);errors.append(partial)
                    uniform.append(energy(linear(z,delta)))
                    per_col=delta.square().sum(0,dtype=torch.float64);weight.append(float(per_col.sum()))
                    diag.append(window(input_part.double().square()@per_col))
                    # Independent FP64 dot products on 16 output coordinates, row 0 pos 16.
                    dm=w[j][sel].double()-self.gold[sel].double()
                    fp.append((dm@input_part[0,0].double()).cpu().numpy())
                unpaid=errors[0];paid=errors[1]+errors[2]
                direct=linear(z,w[0])+linear(zz[1],w[1]-w[0])+linear(zz[2],w[2]-w[0])
                observed=direct-gold
                if codec==arm.split('-')[1] and not torch.allclose(direct,y[:,16:],rtol=1e-4,atol=3e-5):
                    raise ValueError('own-path witness differs')
                self.witness[key+'window']=torch.stack([energy(unpaid),energy(paid),2*window(unpaid.double()*paid),
                      energy(observed),diag[0],diag[1]+diag[2],*uniform,energy(gold)],1).cpu().numpy()
                self.witness[key+'sample']=torch.stack([unpaid[0,0,sel],paid[0,0,sel],observed[0,0,sel]]).cpu().numpy()
                self.witness[key+'fp64']=np.stack(fp);self.witness[key+'weight']=np.asarray(weight)
            return y
    return Measure


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','alternate','model'):p.add_argument(n,type=Path)
    p.add_argument('alt_pin');a=p.parse_args();a.phase='down-errors-screen';a.pin=CATALOG;a.vpin=VBANK
    with wsl.gpu_lock(GPU),ExitStack() as st:run(a,instrument(a,st),CARRIERS,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT)
