"""Cross high-precision endpoints on the *actual* paid/unpaid groups of each token."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA
from harpq.v4_role_strata import ARMS,DEPTH,depth_role,endpoints
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','model'):p.add_argument(n,type=Path)
    p.add_argument('--depth',action='store_true');a=p.parse_args();a.phase='depth-screen' if a.depth else 'strata-screen';a.pin=CATALOG;a.vpin=VBANK
    arms=('base',*DEPTH,'up-unpaid') if a.depth else ARMS
    def effective(k,n):return depth_role(k,int(n.split('.')[2])) if a.depth else k
    with wsl.gpu_lock(GPU),ExitStack() as st:
        def weights(e,n,k):
            role=n.split('.')[-1].split('_')[0]
            return endpoints(effective(k,n),role,e.weights[n],e.gold[n]) if role in ('up','down') else e.weights[n]
        class Net(network(a,arms,{k:(QUOTA,True) for k in arms},group_width=128,weight_for=weights)):
            def __init__(self):
                super().__init__();self.by=original(st,a.model);self.gold={};self.probes={}
                self.extra_receipt.update(probes=self.probes,rule='eight-layer-unpaid-v1' if a.depth else 'all-layers-paid-unpaid-v1',
                                          bf16_shards={n:v[1] for n,v in SHARDS.items()})
            def load(self,n,m,root,crc,fit):
                super().load(n,m,root,crc,fit)
                if n.endswith(('up_proj','down_proj')):
                    if n.endswith('up_proj'):self.gold={}
                    key=n+'.weight';v=self.by[key].get_tensor(key)
                    if v.dtype!=torch.bfloat16 or list(v.shape)!=list(m['shape']):raise ValueError('original geometry')
                    self.gold[n]=v.cuda().float()
            def linear(self,n,x,k):
                y=super().linear(n,x,k)
                if not n.endswith(('up_proj','down_proj')):return y
                i=int(n.split('.')[2]);up=n.endswith('up_proj');role='up' if up else 'down'
                v=x[0,16].double();signal=self.g[0,16] if up else v
                power=signal[self.perm].view(112,128).double().square().sum(1).cpu().numpy()
                rank=np.argsort(-power,kind='stable');key=f'L{i:02d}_{k}_'
                if not np.array_equal(rank,self.witness[key+('ru' if up else 'rd')]):raise ValueError('different witness rank')
                def src(stage):
                    label=effective(k,n);exact=(label in ('both',role+'-all') or label==role+('-paid' if stage else '-unpaid'))
                    return self.gold[n] if exact else self.weights[n][stage]
                if up:
                    # Check a coordinate on each side of the cutoff, plus extremes.
                    idx=self.perm[torch.as_tensor(rank[[0,19,20,111]].copy(),device='cuda')*128+7]
                    ref=torch.stack([src(int(t<2))[idx[t]].double().dot(v) for t in range(4)])
                else:
                    idx=torch.tensor([0,17,1023,4095],device='cuda')
                    depth=np.zeros(112,'i8');depth[rank[:60]]=1;depth[rank[:12]]=2
                    dep=torch.from_numpy(depth).cuda().repeat_interleave(128)[self.inv]
                    # Materialize four rows from their true endpoints, not base plus delta GEMMs.
                    ww=src(0)[idx].clone()
                    for t in (1,2):
                        m=dep==t;ww[:,m]=src(t)[idx][:,m]
                    ref=ww.double()@v
                actual=y[0,16,idx].double()
                self.probes[key+role]=[ref.cpu().tolist(),actual.cpu().tolist()]
                if not torch.linalg.vector_norm(ref-actual)<2e-4*torch.linalg.vector_norm(ref)+1e-7:
                    raise ValueError('materialized endpoint mismatch')
                return y
        run(a,Net,arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT)
