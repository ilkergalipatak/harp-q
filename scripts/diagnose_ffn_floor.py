"""Prospective predictor versus non-serving local-error oracles, stock W2 FFN."""
import argparse
from hashlib import sha256
from pathlib import Path
import torch
from torch.nn.functional import linear
from harpq.ffn_floor import NAMES,diagnostic_rows,framed_bill
from harpq import mixtral_wsl as wsl
from qgroup_study import GPU
from score_ffn_floor import Layer,run

ARMS=('predict','oracle25','oracle75')

class Diagnostic(Layer):
    def __init__(self):
        super().__init__();self.routes={k:{} for k in ARMS}

    def load(self,n,m,root,crc,fit):
        super().load(n,m,root,crc,fit)
        if n in NAMES:
            w=self.weights[n];r,c=m['shape']
            err=(w['full']-w['stock']).double().square().reshape(r//128,128,c//128,128).sum((1,3))
            w['table']=(err/err.max().clamp_min(1e-30)).half()
            self.witness['table'+str(NAMES.index(n))]=w['table'].cpu().numpy()

    def linear(self,n,x,arm):
        w=self.weights[n]
        if 'attn' in w:return linear(x,w['attn'])
        r,c=w['stock'].shape;rows=r//128;k=rows//4
        b=linear(x,w['stock'])
        predicted=x.double().reshape(64,64,c//128,128).square().sum(-1)@w['table'].double().T
        def pick(score,num):return score.argsort(dim=-1,descending=True,stable=True)[:,:,:num]
        pred=pick(predicted,k)
        # Only the oracle/diagnostic below sees all W4 outputs. The predictor
        # indices above are already fixed before those outputs are requested.
        full=linear(x,w['full']);delta=full-b
        actual=delta.double().reshape(64,64,rows,128).square().sum(-1)
        energy=b.double().reshape(64,64,rows,128).square().sum(-1)
        oracle=pick(actual,k)
        chosen=pred if arm=='predict' else oracle if arm=='oracle25' else pick(actual,3*k)
        selected=chosen.sort(-1).values
        arr=selected.cpu().numpy().astype('u1')
        if arr[0,32].tolist()!=diagnostic_rows(x[0,32].cpu().numpy(),w['table'].cpu().numpy(),
                    None if arm=='predict' else delta[0,32].cpu().numpy(),arm):raise ValueError('diagnostic route mismatch')
        # Same-input attainable vs predicted/local rankings at fixed quarter.
        mass=[float(actual.sum())]+[float(actual.gather(-1,z).sum()) for z in (pick(energy,k),pred,oracle,chosen)]
        count=arr.shape[-1]
        self.routes[arm][n]=[count,framed_bill(128,c,list(range(count)),r),sha256(arr.tobytes()).hexdigest(),mass]
        mask=torch.zeros((64,64,rows),dtype=torch.bool,device=x.device).scatter_(-1,selected,True)
        return torch.where(mask.repeat_interleave(128,-1),full,b)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out'):p.add_argument(n,type=Path)
    p.add_argument('pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a,Diagnostic,ARMS)
