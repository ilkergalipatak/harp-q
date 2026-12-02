"""Layer-major full-model causal quality oracle; no native serving clocks."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import ARMS,pick
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_w4_tiers import family


def engine(bank,side,variants,dispersion=False,trace=False):
    class Bands(family(bank,side,variants,include_down_base=True)):
        def __init__(self):
            super().__init__();self.routes={a:{} for a in (('scalar1024',) if dispersion else ('bands8',) if trace else ARMS)}

        def linear(self,n,x,arm):
            w=self.weights[n]
            if 'attn' in w:return linear(x,w['attn'])
            idx=int(n.split('.')[2]);role=n.split('.')[-1];key=f'L{idx:02d}_'
            if role=='gate_proj':
                y=linear(x,w['diag']);self.gate=silu(y);self.routes[arm][n]='diag';return y
            if role=='up_proj':
                if arm=='dense':
                    self.routes[arm][n]='diag';return linear(x,w['diag'])
                cheap=linear(x,w['g2']);estimate=cheap*self.gate
                scalar=arm=='scalar1024';width=1 if scalar else 128
                count=estimate.shape[-1]//width
                k={'base':0,'fixed8':8,'bands8':8,'bands28':28,'bands56':56,'scalar1024':1024,'all':112}[arm]
                score=estimate.view(*x.shape[:2],count,width).double().square().sum(-1)
                if arm=='fixed8':
                    ids=((torch.arange(8,device=x.device)*14+idx%14).expand(*x.shape[:2],8))
                else:ids=score.argsort(dim=-1,descending=True,stable=True)[:,:,:k]
                mask=torch.zeros_like(score,dtype=torch.bool).scatter_(-1,ids,True)
                energy=score.sum();captured=float(score.masked_fill(~mask,0).sum()/energy)
                self.mask=mask.repeat_interleave(width,dim=-1)
                if dispersion:
                    self.witness[key+'touched']=self.mask[:,16:].reshape(64,48,112,128).any(-1).sum(-1).byte().cpu().numpy()
                if arm=='base':y=cheap
                else:y=torch.where(self.mask,linear(x,w['diag']),cheap)
                self.routes[arm][n]=[width,k,captured]
                if arm=='bands8':
                    if trace:self.witness[key+'routes']=ids.sort(-1).values.byte().cpu().numpy()
                    def record(k,t):self.witness[key+k]=t[0,16].detach().cpu().numpy().copy()
                    chosen=np.sort(ids[0,16].cpu().numpy())
                    if not np.array_equal(chosen,pick(estimate[0,16].cpu().numpy(),8)):raise ValueError('selector mismatch')
                    self.witness[key+'ids']=chosen
                    for k,t in [('x',x),('gate',self.gate),('up',y)]:record(k,t)
                return y
            if role!='down_proj':raise ValueError('unexpected graph')
            self.routes[arm][n]='paired-'+arm
            if arm=='dense':return linear(x,w['t8'])
            y=linear(x,w['g2'])
            if arm!='base':y+=linear(x*self.mask,w['t8']-w['g2'])
            if arm=='bands8':
                for k,t in [('dx',x),('down',y)]:self.witness[key+k]=t[0,16].detach().cpu().numpy().copy()
            return y
    return Bands


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side'):p.add_argument(n,type=Path)
    g=p.add_mutually_exclusive_group();g.add_argument('--dispersion',action='store_true');g.add_argument('--trace',action='store_true')
    a=p.parse_args();a.pin=CATALOG;arms=('scalar1024',) if a.dispersion else ('bands8',) if a.trace else ARMS
    with wsl.gpu_lock(GPU):run(a,engine(a.bank,a.side,a.fit.parent,a.dispersion,a.trace),arms,lambda d:d['format']=='B1-T1-ACT-1')
