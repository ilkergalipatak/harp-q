"""Buy healthy complete projections from one of two separately authenticated banks."""
import argparse
from copy import copy
from pathlib import Path
import torch
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.refinement_regret import QUOTA
from harpq.w2_trellis import ROLES,uses_trellis
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network
from score_v4_bank import engine


def mixed(a,arms=ROLES,selector=uses_trellis):
    b=copy(a);b.vbank=a.alternate;b.vpin=a.alt_pin;b.trellis=True
    Alt=engine(b)
    class M(engine(a)):
        def __init__(self):
            super().__init__();self.alt=Alt();self.extra_receipt.update(alt_bank=b.vpin,alt_book=self.alt.extra_receipt['book'])
        def load(self,n,m,root,crc,fit):
            super().load(n,m,root,crc,fit)
            if not uses_trellis('tc-tc',n):return
            if n.endswith('up_proj'):self.alt.weights={}
            self.alt.load(n,m,root,crc,fit)
            if self.alt.proof[n]!=self.proof[n] or not torch.equal(self.perm,self.alt.perm):
                raise ValueError('different physical work or group map')
    return network(a,arms,{k:(QUOTA,True) for k in arms},M,group_width=128,
                   weight_for=lambda e,n,k:(e.alt if selector(k,n) else e).weights[n])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','alternate'):p.add_argument(n,type=Path)
    p.add_argument('alt_pin');a=p.parse_args();a.vpin=VBANK;a.phase='roles-screen';a.pin=CATALOG
    with wsl.gpu_lock(GPU):run(a,mixed(a),ROLES,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT)
