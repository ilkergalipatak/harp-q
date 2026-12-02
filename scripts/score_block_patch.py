"""Blind language test of an actually serialized equal-leaf block correction."""
import argparse
from pathlib import Path
from hashlib import sha256
import torch
from torch.nn.functional import linear,silu
from audit_ffn_floor import INPUT,read
from harpq import mixtral_wsl as wsl
from harpq.block_patch import PAGE,unframe
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import GATE_INPUT,PACKED
from harpq.w4_activation import CATALOG,FIT
from qgroup_study import GPU
from score_ffn_floor import run
from score_leaf_ladder import ladder
from seven_gain_study import selection

ARMS=('wide30','donor30','patch30')


def variant(a):
    meta=read(a.pages/'result.json',a.pages_pin)
    if (meta['fit'],meta['bank'],meta['splits'],set(meta['pages']))!=(
        FIT,PACKED,[24,8],{f'L{i:02d}.patch' for i in range(32)}):raise ValueError('incomplete calibration')
    class E(ladder(a)):
        def __init__(self):
            super().__init__();self.routes={v:{} for v in ARMS};self.extra_receipt['patches']=a.pages_pin
        def load(self,n,*args):
            super().load(n,*args)
            if n.endswith('down_proj'):
                i=int(n.split('.')[2]);name=f'L{i:02d}.patch'
                raw=bound_bytes(a.pages/name,meta['pages'][name],PAGE)
                self.factors=[torch.from_numpy(v.copy()).cuda().float() for v in unframe(raw,i,PACKED)]
        def linear(self,n,x,arm):
            if arm=='wide30':return super().linear(n,x,arm)
            w=self.weights[n]
            if '.self_attn.' in n:return linear(x,w[3])
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.gate=silu(y);self.routes[arm][n]='diag';return y
            if n.endswith('up_proj'):
                lo=linear(x,w['lo']);self.mask,ids=selection(lo,self.gate,self.orders['coact'],30)
                self.patch_x=x;self.routes[arm][n]=[30,sha256(ids.byte().cpu().numpy().tobytes()).hexdigest()]
                return torch.where(self.mask,linear(x,w['hi']),lo)
            y=linear(x,w['lo'])+linear(x*self.mask,w['mid6']-w['lo'])
            if arm=='patch30':
                a,b,c=self.factors;y=y+((self.patch_x@a)@b+c)
            self.routes[arm][n]=[90,PAGE if arm=='patch30' else 0];return y
    return E


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','refit','pages'):p.add_argument(n,type=Path)
    p.add_argument('pages_pin');p.add_argument('--gate',action='store_true');a=p.parse_args()
    a.refit_pin=PACKED;a.pin=CATALOG;a.isolate=False;a.ladder=True
    with wsl.gpu_lock(GPU):run(a,variant(a),ARMS,lambda d:d['format']=='B1-T1-ACT-1',input_pin=GATE_INPUT if a.gate else INPUT)
