"""Causal window-local resident-only refinements on the actual full-model language path."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.lazy_experts import bound_bytes
from harpq.split_purchase import INPUT_C
from harpq.v4_cache_bonus import choose
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_v4_bank import engine

HOT='38afe58eef9b7b3519727e4a0eefa6774f4a9768adb9dd6b9852492ab71cafc1'
ARM='resident-four'


def network(a):
    hot=np.frombuffer(bound_bytes(a.hot,HOT,10752),'?').reshape(32,112,3)
    class E(engine(a)):
        def __init__(self):
            super().__init__();self.routes={ARM:{}};self.extra_receipt.update(hot=HOT,mode='resident-four-v1')

        def linear(self,n,x,arm):
            w=self.weights[n];i=int(n.split('.')[2])
            if '.self_attn.' in n:return linear(x,w)
            self.routes[arm][n]='diag' if n.endswith('gate_proj') else ARM
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.g=silu(y);return y
            def rank(v):
                z=v.index_select(-1,self.perm).reshape(64,64,112,128).double().square().sum(-1)
                return z.argsort(dim=-1,descending=True,stable=True).byte().cpu().numpy()
            def buy(r,j,quota,ancestor=None):
                m,_,_=choose(r,quota,hot[i,:,j],ancestor)
                self.witness[f'L{i:02d}_mask{j}']=np.packbits(m,axis=-1)
                return m
            def channels(m):
                return torch.from_numpy(m).cuda().repeat_interleave(128,-1).index_select(-1,self.inv)
            if n.endswith('up_proj'):
                ru=rank(self.g);mu=buy(ru,0,20)
                y=torch.where(channels(mu),linear(x,w[1]),linear(x,w[0]))
                rd=rank(y*self.g);m1=buy(rd,1,60);m2=buy(rd,2,12,m1)
                self.m1=channels(m1&~m2);self.m2=channels(m2)
                self.witness[f'L{i:02d}_up']=ru;self.witness[f'L{i:02d}_down']=rd
                return y
            return linear(x,w[0])+linear(x*self.m1,w[1]-w[0])+linear(x*self.m2,w[2]-w[0])
    return E


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','hot'):p.add_argument(k,type=Path)
    p.add_argument('phase',choices=('bonus-screen','bonus-confirm'));a=p.parse_args();a.pin=CATALOG;a.vpin=VBANK
    with wsl.gpu_lock(GPU):run(a,network(a),(ARM,),lambda d:d['format']=='B1-T1-ACT-1',
                              input_pin=CAL_INPUT if a.phase=='bonus-screen' else INPUT_C)
