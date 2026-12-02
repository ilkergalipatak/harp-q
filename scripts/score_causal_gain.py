"""Measure single fit probes or apply an already sealed optional gain page on full histories."""
import argparse
from hashlib import sha256
from pathlib import Path
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT
from harpq.causal_gain import ARMS,grid,open_page
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank'):p.add_argument(k,type=Path)
    p.add_argument('--page',type=Path);p.add_argument('--page-pin');a=p.parse_args()
    if bool(a.page)!=bool(a.page_pin):raise ValueError('missing gain identity')
    fit=a.page is None;received=None
    if fit:pol={k:grid(k) for k in ARMS}
    else:
        try:
            with a.page.open('rb') as f:raw=f.read(4097)
        except OSError:raw=None
        received=sha256(raw).hexdigest() if raw is not None else None
        pol={'base':[0]*4,'unit':[0]*4,'gain':open_page(raw,a.page_pin)}
    a.phase='causal-gain';a.pin=CATALOG;a.vpin=VBANK;arms=tuple(pol)
    quotas={k:((20,60,12 if k=='base' else 11,0),True) for k in arms}
    with wsl.gpu_lock(GPU):
        class Net(network(a,arms,quotas,group_width=128)):
            def __init__(self):
                super().__init__();self.extra_receipt.update(steps=pol,expected=a.page_pin,received=received,
                                                             gain_rule='output-before-add-v1')
            def linear(self,n,x,k):
                y=super().linear(n,x,k)
                if n.endswith('.down_proj'):
                    i=int(n.split('.')[2]);step=pol[k][i//8]
                    if step:y=y*(1+step/16)
                    if k==arms[-1]:self.witness[f'L{i:02d}_scaled']=y[0,16].cpu().numpy().copy()
                return y
        run(a,Net,arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT if fit else CAL_INPUT,input_rows=32 if fit else 64)
