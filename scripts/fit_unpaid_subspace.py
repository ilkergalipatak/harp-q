"""Unpaid-up-only subspace probe on the original baseline; never changes its outputs."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT
from harpq.conditional_up import VBANK
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA
from harpq.v4_unpaid_subspace import factor_bill
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


def probe(e,n,x):
    i=int(n.split('.')[2]);x=x.reshape(2048,4096).double();train=x[:1024]
    vals,u=torch.linalg.eigh(train@train.T);u=u[:,-8:];vals=vals[-8:]
    if vals.min()<=0:raise ValueError('degenerate fit')
    b=(train.T@u)/vals.sqrt()
    signs=b[b.abs().argmax(dim=0),torch.arange(8,device='cuda')].sign();b=b*signs
    residual=(train.T@(train@b)-b*vals).norm()/(b*vals).norm()
    if residual>1e-8:raise ValueError('PCA witness')
    b=b.half().double();key=n+'.weight';raw=e.by[key].get_tensor(key)
    if raw.dtype!=torch.bfloat16 or raw.shape!=(14336,4096):raise ValueError('wrong teacher')
    delta=raw.cuda().double()-e.weights[n][0].double();c=(delta@b).half().double()
    g=e.g.reshape(2048,14336);sums=[];probes=[]
    # Exact fixed-rank numerical model after FP16 storage. FP64 local geometry is
    # not a claim about the speed or rounding of a future fused serving kernel.
    for off in range(0,2048,128):
        xx=x[off:off+128];gg=g[off:off+128].double()
        order=gg[:,e.perm].reshape(128,112,128).square().sum(-1).argsort(dim=-1,descending=True,stable=True)
        un=torch.ones_like(order,dtype=torch.bool).scatter_(1,order[:,:20],False)
        mask=un.repeat_interleave(128,-1)[:,e.inv];w=gg.square()*mask
        d=xx@delta.T;v=(xx@b)@c.T
        rows=torch.stack([(z*w).reshape(2,64,-1).sum((1,2)) for z in (d*d,(d-v).square(),v*v,d*v)],1)
        sums.extend(rows.cpu().tolist())
        if off==1024:
            t=16;j=int(e.perm[int(order[t,20])*128+7])
            if not mask[t,j]:raise ValueError('probe was paid')
            cpu=lambda z:z.cpu().numpy()
            xt,dt,bt=map(cpu,(xx[t],delta[j],b))
            ct=(dt@bt).astype('<f2').astype('f8')
            expect=[float(xt@dt),float((xt@bt)@ct)];obs=[float(d[t,j]),float(v[t,j])]
            if not np.allclose(expect,obs,rtol=2e-10,atol=2e-10):raise ValueError('independent dot witness')
            probes=[expect,obs]
    return dict(energy=sums,probe=probes,eigen_relative=float(residual))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','model'):p.add_argument(n,type=Path)
    a=p.parse_args();a.phase='unpaid-subspace-fit';a.pin=CATALOG;a.vpin=VBANK
    with wsl.gpu_lock(GPU),ExitStack() as st:
        class Net(network(a,('base',),{'base':(QUOTA,True)},group_width=128)):
            def __init__(self):
                super().__init__();self.by=original(st,a.model);self.details={}
                self.extra_receipt.update(details=self.details,bill=factor_bill(),bf16_shards={n:v[1] for n,v in SHARDS.items()})
            def linear(self,n,x,k):
                y=super().linear(n,x,k)
                if n.endswith('up_proj'):self.details[n.split('.')[2]]=probe(self,n,x)
                return y
        run(a,Net,('base',),lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT,input_rows=32)
