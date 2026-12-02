"""Apply a frozen layer budget or replace one down projection with its original weights."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import torch
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.down_transfer import ARMS,quota
from harpq.mistral_spec import SHARDS
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','model'):
        p.add_argument(n,type=Path)
    a=p.parse_args();a.phase='transfer-screen';a.pin=CATALOG;a.vpin=VBANK
    with wsl.gpu_lock(GPU),ExitStack() as st:
        class Net(network(a,ARMS,lambda k,i:(quota(k,i),True),group_width=128)):
            def __init__(self):
                super().__init__();key='model.layers.1.mlp.down_proj.weight'
                orig=original(st,a.model);raw=orig[key].get_tensor(key)
                if raw.dtype!=torch.bfloat16 or tuple(raw.shape)!=(4096,14336):raise ValueError('wrong original down')
                self.gold=raw.cuda().float()
                self.extra_receipt.update(transfer='32-deep-or-wide-v1',bf16_shards={k:h for k,(_,h) in SHARDS.items()})
            def linear(self,n,x,k):
                if k=='bf16' and n=='model.layers.1.mlp.down_proj':
                    y=torch.nn.functional.linear(x,self.gold);self.routes[k][n]='original-bf16'
                    self.witness['L01_down']=y[0,16].cpu().numpy().copy()
                    return y
                return super().linear(n,x,k)
        run(a,Net,ARMS,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT)
