"""Layer-major language oracle for independently purchased up and down chains."""
import argparse
from pathlib import Path
import torch
from torch.nn.functional import linear,silu
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.split_purchase import ARMS,CONTROL,INPUT_C
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_v4_bank import engine


def network(a,arms,policy=ARMS,base=None,*,group_width=None,weight_for=None,unpaid_up=None):
    class E(base or engine(a)):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in arms};self.extra_receipt.update(witness_arm=arms[-1],position=[0,16])
        def linear(self,n,x,arm):
            w=self.weights[n] if weight_for is None else weight_for(self,n,arm)
            tr=self.routes[arm];i=int(n.split('.')[2])
            q,two=policy(arm,i) if callable(policy) else policy[arm]
            width=group_width or (128 if arm in ARMS else 32);groups=14336//width
            key=f'L{i:02d}_';watch=arm==arms[-1]
            if '.self_attn.' in n:return linear(x,w)
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.g=silu(y);tr[n]='diag';return y
            def rank(v):
                energy=v.index_select(-1,self.perm).reshape(*v.shape[:2],groups,width).double().square().sum(-1)
                return energy.argsort(dim=-1,descending=True,stable=True)
            def mask(r,k):
                p=torch.zeros_like(r,dtype=torch.bool).scatter_(-1,r[...,:k],True)
                return p.repeat_interleave(width,-1).index_select(-1,self.inv)
            if n.endswith('up_proj'):
                lo=linear(x,w[0]);ru=rank(self.g if two else lo*self.g)
                if unpaid_up is not None:lo=unpaid_up(self,n,x,arm,lo)
                y=torch.where(mask(ru,q[0]),linear(x,w[1]),lo) if q[0] else lo
                rd=rank(y*self.g) if two else ru
                if a.phase in ('reuse-screen','reuse-confirm'):
                    if arm!='down60-twopass' or not two or width!=128 or tuple(q)!=(20,60,12,0):
                        raise ValueError('unexpected V4 reuse policy')
                    self.witness[key+'paid']=torch.cat((ru[:,:,:20],rd[:,:,:60]),-1).byte().cpu().numpy().copy()
                if a.phase in ('upshift-screen','upshift-confirm'):
                    self.witness[key+arm+'_paid']=torch.cat((ru[:,:,:q[0]],rd[:,:,:q[1]]),-1).byte().cpu().numpy().copy()
                self.m={k:mask(rd,k) for k in set(q[1:]) if k}
                tr[n]=list(q)
                # Per-arm evidence is small; full independent physical witness only for last arm.
                for label,v in [('ru',ru),('rd',rd)]:
                    self.witness[key+arm+'_'+label]=v[0,16].to(torch.uint8 if width==128 else torch.int16).cpu().numpy().copy()
                if watch:
                    for label,t in [('x',x),('gate',self.g),('up',y)]:self.witness[key+label]=t[0,16].cpu().numpy().copy()
                    if a.phase in ('split-proof','sub-proof') and i==0:
                        self.fault_z=(lo*self.g)[0,16];self.fault_rd=rank(lo*self.g)[0,16]
                        self.witness[key+'fault_up']=lo[0,16].cpu().numpy().copy()
                        self.witness[key+'fault_rd']=self.fault_rd.to(torch.uint8 if width==128 else torch.int16).cpu().numpy().copy()
                return y
            y=linear(x,w[0])
            for j,(count,deeper) in enumerate(zip(q[1:],(*q[2:],0),strict=True),1):
                if count==deeper:continue
                m=self.m[count] if not deeper else self.m[count]&~self.m[deeper]
                y=y+linear(x*m,w[j]-w[0])
            tr[n]='split-'+arm
            if watch:self.witness[key+'down']=y[0,16].cpu().numpy().copy()
            if watch and a.phase in ('split-proof','sub-proof') and i in (0,17):
                z=self.fault_z if i==0 else x[0,16];out=linear(z,w[0])
                if i==0:
                    for j,(k,k2) in enumerate(zip(q[1:],(*q[2:],0),strict=True),1):
                        if k==k2:continue
                        mm=torch.zeros(groups,dtype=torch.bool,device=z.device)
                        mm[self.fault_rd[k2:k]]=True
                        out+=linear(z*mm.repeat_interleave(width)[self.inv],w[j]-w[0])
                self.witness[key+'fault_down']=out.cpu().numpy().copy()
            return y
    return E


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank'):p.add_argument(k,type=Path)
    p.add_argument('phase',choices=('split-screen','split-confirm','split-proof','reuse-screen','reuse-confirm','reuse-gold'));p.add_argument('--choice',choices=list(ARMS))
    p.add_argument('--export-logits',action='store_true');a=p.parse_args()
    if a.export_logits and a.phase not in ('reuse-screen','reuse-confirm'):raise ValueError('wrong temperature panel')
    screen=a.phase=='split-screen'
    if screen==bool(a.choice) or a.choice and (a.choice==CONTROL or sum(ARMS[a.choice][0])!=92):raise ValueError('unexpected arm')
    arms=tuple(ARMS) if screen else (a.choice,) if a.phase=='split-proof' else (CONTROL,a.choice);a.vpin=VBANK;a.pin=CATALOG
    if a.phase.startswith('reuse-'):
        if a.choice!='down60-twopass':raise ValueError('expected frozen V4 cache arm')
        arms=(a.choice,)
    with wsl.gpu_lock(GPU):run(a,network(a,arms),arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT if screen or a.phase=='reuse-screen' else INPUT_C)
