"""Causal mask decided by the current SiLU gate before up, not by realized up outputs."""
import argparse
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT
from harpq.cold_up_groups import SKIPS,PROBES
from harpq.conditional_up import VBANK
from harpq.refinement_regret import QUOTA
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


def adjusted(e,n,x,k,lo):
    if k=='base':return lo
    i=int(n.split('.')[2]);s=int(k[1:])
    if e.planned!=(i,k):raise ValueError('no gate decision')
    for j,(row,pos) in enumerate(PROBES):
        prefix=f'P{i}_{k}_{j}_'
        for label,t in [('gate',e.g[row,pos][e.perm]),('x',x[row,pos]),('base',lo[row,pos][e.perm]),
                        ('mask',e.mask[row,pos])]:
            e.witness[prefix+label]=t.cpu().numpy().copy()
    return torch.where(e.mask.repeat_interleave(128,-1).index_select(-1,e.inv),lo,0.)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank'):p.add_argument(n,type=Path)
    a=p.parse_args();a.vpin=VBANK;a.pin=CATALOG;a.phase='cold-up'
    arms=('base',*(f's{s}' for s in SKIPS))
    class Net(network(a,arms,{k:(QUOTA,True) for k in arms},group_width=128,unpaid_up=adjusted)):
        def linear(self,n,x,k):
            y=super().linear(n,x,k)
            if k=='base':return y
            i=int(n.split('.')[2]);s=int(k[1:])
            if n.endswith('gate_proj'):
                rank=self.g.index_select(-1,self.perm).reshape(*x.shape[:2],112,128).double().square().sum(-1).argsort(dim=-1,descending=True,stable=True)
                self.mask=torch.zeros_like(rank,dtype=torch.bool).scatter_(-1,rank[...,:112-s],True)
                self.planned=(i,k)
            elif n.endswith('up_proj'):
                for j,(row,pos) in enumerate(PROBES):
                    self.witness[f'P{i}_{k}_{j}_up']=y[row,pos][self.perm].cpu().numpy().copy()
            return y
    with wsl.gpu_lock(GPU):run(a,Net,arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT,input_rows=32)
