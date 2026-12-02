"""Paid sparse BF16 exception diagnostic on the existing blind development panel."""
import argparse
from pathlib import Path
import torch
from audit_rank_budget import read
from audit_w2_first import BANK
from harpq import mixtral_wsl as wsl
from harpq.ffn_floor import NAMES
from harpq.lazy_experts import bound_bytes
from harpq.w2_sparse import unpage
from qgroup_study import GPU
from score_ffn_floor import run
from score_w2_first import make_layer,validate

MODES=('s4','g2','t4','t6')
ARMS=tuple(k+'-'+l for k in MODES for l in ('top','random'))
ROLES=tuple(k+'-'+role for k in ('s4','t4') for role in ('gate','up','down'))

def patched(bank,side,pin,split):
    doc=read(side/'manifest.json',pin)
    if (doc['format']!='HQSX0001' or doc['bank']!=BANK or doc['seed']!=520066 or set(doc['matrices'])!=set(NAMES)):
        raise ValueError('wrong exception catalog')
    class Patch(make_layer(bank)):
        def __init__(self):
            super().__init__();self.routes={a:{} for a in (ROLES if split else ARMS)};self.extra_receipt={'sidepin':pin}
        def load(self,n,m,root,crc,fit):
            super().load(n,m,root,crc,fit)
            if n not in fit:return
            ws=self.weights[n];ww={};r,c=m['shape']
            for lane in (('top',) if split else ('top','random')):
                data=bound_bytes(side/(n+'.'+lane),doc['matrices'][n][lane],4096)
                ix,val=unpage(data,n,BANK,r*c,lane);ids=torch.from_numpy(ix.astype('i8')).cuda()
                exact=torch.from_numpy(val.copy()).view(torch.bfloat16).cuda().float()
                for mode in (('s4','t4') if split else MODES):
                    w=ws[mode].clone();w.view(-1)[ids]=exact;ww[mode+'-'+lane]=w
                    if split:ww[mode]=ws[mode]
            self.weights[n]=ww;self.proof[n]+=4096 if split else 8192
        def linear(self,n,x,arm):
            w=self.weights[n]
            if 'attn' in w:return torch.nn.functional.linear(x,w['attn'])
            if split:
                mode,role=arm.split('-');on=n.endswith('.mlp.'+role+'_proj');key=mode+'-top' if on else mode
            else:key=arm;on=True
            self.routes[arm][n]=[key,256 if on else 0,4096 if on else 0]
            return torch.nn.functional.linear(x,w[key])
    return Patch

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out'):p.add_argument(n,type=Path)
    p.add_argument('pin');p.add_argument('side',type=Path);p.add_argument('sidepin');p.add_argument('--split',action='store_true');a=p.parse_args()
    if a.pin!=BANK:raise ValueError('wrong packet bank')
    with wsl.gpu_lock(GPU):run(a,patched(a.fit.parent,a.side,a.sidepin,a.split),ROLES if a.split else ARMS,validate)
