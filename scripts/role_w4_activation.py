"""Counterfactual only. Frozen diag or original BF16 per FFN role on its own trajectory."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import torch
from safetensors import safe_open
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_w4_activation import layer

ROLES=('gate','up','down')
ARMS=('diag','orig',*(f'{p}-{k}' for p in ('restore','keep') for k in ROLES))

def original(arm,name):
    if arm not in ARMS:raise ValueError('unknown intervention')
    if arm in ('diag','orig'):return arm=='orig'
    prefix,role=arm.split('-')
    return name.endswith('.mlp.'+role+'_proj')==(prefix=='restore')

def intervention(a,refs):
    class R(layer(a.bank,a.side,a.fit.parent)):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in ARMS}
        def load(self,n,m,root,crc,fit):
            super().load(n,m,root,crc,fit)
            if n not in fit:return
            key=n+'.weight';w=refs[key].get_tensor(key)
            if w.dtype!=torch.bfloat16 or list(w.shape)!=m['shape']:raise ValueError('wrong teacher matrix')
            self.weights[n]={'diag':self.weights[n]['diag'],'orig':w.cuda().float()}
            self.proof[n]+=w.numel()*2
        def linear(self,n,x,arm):
            w=self.weights[n]
            if 'attn' in w:return torch.nn.functional.linear(x,w['attn'])
            k='orig' if original(arm,n) else 'diag';self.routes[arm][n]=k
            return torch.nn.functional.linear(x,w[k])
    return R

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','model'):p.add_argument(n,type=Path)
    a=p.parse_args();a.pin=CATALOG
    with wsl.gpu_lock(GPU),ExitStack() as st:
        refs={}
        for file,(sz,h) in SHARDS.items():
            path=a.model/file
            if path.stat().st_size!=sz or sha256_file(path)!=h:raise ValueError('wrong original weights')
            data=st.enter_context(safe_open(path,framework='pt',device='cpu'));refs.update({k:data for k in data.keys()})
        run(a,intervention(a,refs),ARMS,lambda d:d['format']=='B1-T1-ACT-1')
