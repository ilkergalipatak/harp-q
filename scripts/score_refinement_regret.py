"""Calibration only: give an explicitly privileged router the unbought corrections."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.refinement_regret import ARMS,QUOTA
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_v4_bank import engine


def top(scores,k):
    rank=scores.argsort(dim=-1,descending=True,stable=True)
    return torch.zeros_like(scores,dtype=torch.bool).scatter_(-1,rank[...,:k],True)


def group_errors(w,x,perm,group):
    """Report group output SSE relative to the last available (W8) endpoint."""
    pos=x.shape[:-1];z=x.index_select(-1,perm).reshape(-1,112,128)
    scores=[];checks=[]
    for k in range(3):
        delta=(w[3]-w[k]).index_select(1,perm).T.reshape(112,128,4096).contiguous()
        chunks=[]
        for part in z.split(128):
            correction=torch.bmm(part.transpose(0,1).contiguous(),delta)
            chunks.append(correction.square().sum(-1,dtype=torch.float64).T)
        s=torch.cat(chunks,0);scores.append(s.reshape(*pos,112))
        # Recompute one predeclared group per layer in FP64, independent of
        # batch shapes, bmm accumulation, and the packed delta layout.
        ids=perm[128*group:128*(group+1)]
        mat=(w[3][:,ids].cpu().numpy().astype('f8')-w[k][:,ids].cpu().numpy().astype('f8'))
        xx=x[0,16,ids].cpu().numpy().astype('f8');v=mat@xx;checks.append(float(v@v))
    return scores,np.array(checks)


def model(a):
    class M(engine(a)):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in ARMS}
            self.extra_receipt.update(rule='refinement-regret-v1',position=[0,16],quota=list(QUOTA))
        def linear(self,n,x,arm):
            w=self.weights[n];tr=self.routes[arm];i=int(n.split('.')[2])
            if '.self_attn.' in n:return linear(x,w)
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.g=silu(y);tr[n]='diag';return y
            key=f'L{i:02d}_{arm}_';store=lambda k,v:self.witness.__setitem__(key+k,v[0,16].cpu().numpy().copy())
            def groups(v):return v.index_select(-1,self.perm).reshape(*v.shape[:2],112,128)
            def expand(m):return m.repeat_interleave(128,-1).index_select(-1,self.inv)
            if n.endswith('up_proj'):
                lo=linear(x,w[0]);hi=linear(x,w[1]);private=arm in ('priv-up','priv-both')
                v=self.g*(hi-lo) if private else self.g;g=groups(v)
                m=top(g.double().square().sum(-1),20);store('u_input',g);store('u_mask',m)
                tr[n]='privileged' if private else 'cheap'
                return torch.where(expand(m),hi,lo)
            cheap=groups(x).double().square().sum(-1)
            if arm in ('priv-down','priv-both'):
                group=(7*i+11)%112;e,cpu=group_errors(w,x,self.perm,group)
                m1=top(e[0]-e[1],60);m2=top((e[1]-e[2]).masked_fill(~m1,-torch.inf),12)
                for j,err in enumerate(e):store('e'+str(j),err)
                self.witness[key+'cpu']=cpu;tr[n]='privileged'
            else:
                m1=top(cheap,60);m2=top(cheap,12);tr[n]='cheap'
            store('d_cheap',cheap);store('d_depth',m1.byte()+m2.byte())
            if torch.any(m2&~m1):raise ValueError('unfunded second leaf')
            y=linear(x,w[0])+linear(x*expand(m1&~m2),w[1]-w[0])
            return y+linear(x*expand(m2),w[2]-w[0])
    return M


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank'):p.add_argument(n,type=Path)
    a=p.parse_args();a.vpin=VBANK;a.pin=CATALOG
    with wsl.gpu_lock(GPU):run(a,model(a),ARMS,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT)
