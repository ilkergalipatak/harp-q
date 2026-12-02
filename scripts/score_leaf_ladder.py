"""Blind quality oracle for nested partial joint packets, fixed 92 leaves/layer."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from attention_funded_bands import variant
from harpq import mixtral_wsl as wsl
from harpq.leaf_ladder import ARMS,counts,extent_lengths
from harpq.learned_bands import GATE_INPUT,PACKED
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import INPUT,run


def ladder(a):
    class E(variant(a,('w6-23',))):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in ARMS}
        def policy(self,arm):
            return 'wide30' if arm=='hybrid30' else arm
        def cheap(self,n,w,arm):
            return w['lo']
        def linear(self,n,x,arm):
            if arm=='w6-23':return super().linear(n,x,arm)
            policy=self.policy(arm)
            w=self.weights[n];ks=counts(policy)
            if '.self_attn.' in n:return linear(x,w[3])
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.gate=silu(y);self.routes[arm][n]='diag';return y
            if n.endswith('up_proj'):
                cheap=linear(x,self.cheap(n,w,arm));perm=self.orders['coact']
                energy=(cheap*self.gate).index_select(-1,perm).reshape(*x.shape[:2],112,128).double().square().sum(-1)
                rank=energy.argsort(dim=-1,descending=True,stable=True)
                self.masks={}
                for k in sorted(set(ks)-{0}):
                    phys=torch.zeros_like(energy,dtype=torch.bool).scatter_(-1,rank[...,:k],True)
                    mask=torch.empty_like(cheap,dtype=torch.bool);mask[...,perm]=phys.repeat_interleave(128,-1)
                    self.masks[k]=mask
                i=int(n.split('.')[2]);key=f'L{i:02d}_{arm}_'
                top=rank[...,:ks[0]].byte().cpu().numpy();self.witness[key+'rank']=top
                self.witness[key+'extents']=extent_lengths(policy,rank[0,16].cpu().numpy())
                # Store one physical-input witness for independent sparse partial reads.
                self.witness[key+'x']=x[0,16].cpu().numpy().copy()
                self.witness[key+'gate']=self.gate[0,16].cpu().numpy().copy()
                y=torch.where(self.masks[ks[0]],linear(x,w['hi']),cheap)
                self.witness[key+'up']=y[0,16].cpu().numpy().copy()
                self.routes[arm][n]=list(ks);return y
            # Disjoint depth masks so a group buys one endpoint, not two residuals
            # twice. Exact coordinates have identical values in all endpoints.
            low=self.cheap(n,w,arm);y=linear(x,low)
            for k,deeper,key in zip(ks[1:],(*ks[2:],0),('mid4','mid6','hi'),strict=True):
                if k<=deeper:continue
                mask=self.masks[k] if not deeper else self.masks[k]&~self.masks[deeper]
                y+=linear(x*mask,w[key]-low)
            i=int(n.split('.')[2]);self.witness[f'L{i:02d}_{arm}_down']=y[0,16].cpu().numpy().copy()
            self.routes[arm][n]='paired-'+arm;return y
    return E


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','refit'):p.add_argument(n,type=Path)
    p.add_argument('--gate',action='store_true');a=p.parse_args();a.refit_pin=PACKED;a.pin=CATALOG;a.isolate=False;a.ladder=True
    with wsl.gpu_lock(GPU):run(a,ladder(a),tuple(ARMS),lambda d:d['format']=='B1-T1-ACT-1',input_pin=GATE_INPUT if a.gate else INPUT)
