"""Export 32 fixed design matrices from real W2 rows; no labels and no model changes."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA
from harpq.v4_unpaid_scale import LAYERS,BANDS
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','model'):p.add_argument(n,type=Path)
    a=p.parse_args();a.phase='unpaid-scale-fit';a.vpin=VBANK;a.pin=CATALOG
    with wsl.gpu_lock(GPU),ExitStack() as st:
        class Net(network(a,('base',),{'base':(QUOTA,True)},group_width=128)):
            def __init__(self):
                super().__init__();self.by=original(st,a.model);self.details={}
                self.extra_receipt.update(designs=self.details,bf16_shards={n:v[1] for n,v in SHARDS.items()})
            def save_up_bodies(self,parts):
                self.scales=[];self.codes=[]
                for k in BANDS:
                    self.scales.append(np.frombuffer(parts[k],'<f2',count=128*64).reshape(128,64)[7].copy())
                    self.codes.append(np.frombuffer(parts[k],'u1',offset=2*128*64).reshape(128,1024)[7].copy())
            def linear(self,n,x,k):
                out=super().linear(n,x,k);i=int(n.split('.')[2])
                if not n.endswith('up_proj') or i not in LAYERS:return out
                xx=x.reshape(2048,64,64).double();ss=np.stack(self.scales);codes=np.stack(self.codes)
                indices=self.perm[torch.tensor(BANDS,device='cuda')*128+7]
                cb=self.cb[torch.from_numpy(codes).cuda().long()].reshape(8,64,64)
                original_s=torch.from_numpy(ss).cuda().float();stored=(cb*original_s[:,:,None]).reshape(8,4096)
                if not torch.equal(stored,self.weights[n][0][indices]):raise ValueError('wrong physical W2 groups')
                key=n+'.weight';bf=self.by[key].get_tensor(key)
                if bf.shape!=(14336,4096) or bf.dtype!=torch.bfloat16:raise ValueError('wrong teacher')
                gold=bf[indices.cpu()].cuda().double();target=(xx.reshape(2048,-1)@gold.T).T
                phi=torch.einsum('tgc,rgc->rtg',xx,cb.double())
                base=(xx.reshape(2048,-1)@stored.double().T).T
                if not torch.allclose((phi*original_s[:,None]).sum(-1),base,rtol=1e-9,atol=1e-11):
                    raise ValueError('scale design does not reconstruct W2 dot')
                gate=self.g.reshape(2048,-1);power=gate[:,self.perm].reshape(2048,112,128).double().square().sum(-1)
                paid=power.argsort(dim=-1,descending=True,stable=True)[:,:20];bands=torch.tensor(BANDS,device='cuda')
                unpaid=(paid[:,:,None]!=bands).all(1).T
                f=a.out/f'L{i:02d}.npz'
                with f.open('xb') as fd:
                    np.savez_compressed(fd,phi=phi.cpu().numpy(),scales=ss,codes=codes,target=target.cpu().numpy(),
                        gate=gate[:,indices].T.cpu().numpy(),unpaid=unpaid.cpu().numpy(),base=base.cpu().numpy())
                self.details[str(i)]=sha256_file(f)
                return out
        run(a,Net,('base',),lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT,input_rows=32)
