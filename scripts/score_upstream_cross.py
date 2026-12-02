"""Cross all upstream originals and the second block's original down projection."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import torch
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA
from harpq.upstream_cross import ARMS,is_original
from harpq.w4_activation import CATALOG
from preflight_v4 import original
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


def bind_input(x):
    h=sha256()
    for block in x.split(2):h.update(block.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','model'):p.add_argument(n,type=Path)
    a=p.parse_args();a.phase='upstream-screen';a.pin=CATALOG;a.vpin=VBANK
    with wsl.gpu_lock(GPU),ExitStack() as st:
        class Net(network(a,ARMS,{k:(QUOTA,True) for k in ARMS},group_width=128)):
            def __init__(self):
                super().__init__();self.by=original(st,a.model);self.gold={};self.layer=-1
                self.sources={k:{} for k in ARMS};self.pairs={}
                self.extra_receipt.update(cross='PUD-1',sources=self.sources,down_inputs=self.pairs,
                                          bf16_shards={n:v[1] for n,v in SHARDS.items()})
            def load(self,n,m,root,crc,fit):
                i=int(n.split('.')[2])
                if self.layer!=i:self.gold={};self.layer=i
                super().load(n,m,root,crc,fit)
                if i<=1:
                    key=n+'.weight';raw=self.by[key].get_tensor(key)
                    if raw.dtype!=torch.bfloat16 or list(raw.shape)!=list(m['shape']):raise ValueError('original shape/dtype')
                    self.gold[n]=raw.cuda().float()
            def linear(self,n,x,k):
                orig=is_original(k,n);self.sources[k][n]='original' if orig else 'quant'
                if n=='model.layers.1.mlp.down_proj':
                    self.pairs[k]=bind_input(x)
                    if k[1]=='1' and not orig:
                        # There was no quantized up call: rank the actually produced FFN input.
                        energy=x.index_select(-1,self.perm).reshape(*x.shape[:2],112,128).double().square().sum(-1)
                        order=energy.argsort(dim=-1,descending=True,stable=True)
                        self.m={j:torch.zeros_like(order,dtype=torch.bool).scatter_(-1,order[...,:j],True)
                                .repeat_interleave(128,-1).index_select(-1,self.inv) for j in (60,12)}
                        self.witness['L01_'+k+'_rd']=order[0,16].byte().cpu().numpy().copy()
                if not orig:return super().linear(n,x,k)
                if '.mlp.' in n:self.routes[k][n]='original'
                return torch.nn.functional.linear(x,self.gold[n])
        run(a,Net,ARMS,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT)
