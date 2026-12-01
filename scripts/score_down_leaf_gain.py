"""Qswap-fit-only gain intervention; diagnostic and live language scores stay separate."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear
from safetensors import safe_open
from budget_scope import cgroup
from build_down_leaf_gain import checkpoint
from harpq import mixtral_wsl as wsl
from harpq.down_generation import PACK
from harpq.down_leaf_gain import ranked
from harpq.lazy_experts import bound_bytes
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mistral_spec import SHARDS
from harpq.mlp_leaf_trade import DEV_SEAL,separate
from harpq.physical_cohort import PROMPT_DEV
from harpq.qgroup import SEAL as PREVIOUS
from harpq.qswap import SEAL,PINS
from qgroup_study import GPU,write
from score_mlp_leaf_trade import Trade,forward,read


def engine(a,table):
    diagnostic=a.policy=='energy'
    owners=checkpoint(a.model,False) if diagnostic else {}
    class Gains(Trade):
        def __init__(self,*args):
            super().__init__(*args)
            self.cf=torch.from_numpy(table.copy()).cuda()
            if not np.array_equal(self.cf.cpu().numpy(),table):raise ValueError('sidecar transfer')
            self.errors={};self.turnover={};self.shadow=None

        def weighted(self,i,x,k):
            z=x.double().square().mul_(self.cf[i]).reshape(32,64,224,64).sum(-1)
            if not torch.isfinite(z).all():raise ValueError('nonfinite weight-adjusted scores')
            ids=torch.argsort(z,dim=-1,descending=True,stable=True)[...,:k]
            flags=torch.zeros_like(z,dtype=torch.bool).scatter_(-1,ids,True)
            packed=ids.cpu().numpy().astype('<u2')
            for b,t in ((0,63),(31,0)):
                gold=ranked(x[b,t:t+1].cpu().numpy(),table[i],64,k)[0]
                if not np.array_equal(gold,packed[b,t]):raise ValueError('gain ranking mismatch')
            row=dict(shape=list(packed.shape),sha=sha256(packed.tobytes()).hexdigest(),
                     last=packed[0,63].tolist())
            return flags.repeat_interleave(64,-1),row

        def mask(self,i,key,x,k):
            if key=='up':return super().mask(i,key,x,k)
            if a.policy=='gain-last-energy' and i==31 or a.policy=='energy-last-gain' and i!=31:
                return super().mask(i,key,x,k)
            mask,rec=self.weighted(i,x,k)
            if not diagnostic:
                self.routes[f'{i}-down']=rec
                return mask
            base=super().mask(i,key,x,k)
            self.shadow=mask
            self.turnover[i]=dict(shadow=rec,replaced=[
                int((mask[:,s,::64]&~base[:,s,::64]).sum()) for s in (slice(16),slice(16,None))])
            return base

        def down_output(self,n,x,mask,lo,delta):
            y=super().down_output(n,x,mask,lo,delta)
            if not diagnostic:return y
            i=int(n.split('.')[2])
            alt=super().down_output(n,x,self.shadow,lo,delta)
            self.shadow=None
            with safe_open(owners[n],framework='pt',device='cpu') as shard:
                src=shard.get_slice(n+'.weight')
                if src.get_shape()!=[4096,14336] or src.get_dtype()!='BF16':raise ValueError('down reference geometry')
                w=torch.empty_like(lo)
                for row in range(0,4096,128):w[row:row+128].copy_(src[row:row+128].float())
            ref=linear(x,w)
            for b,t in ((0,63),(31,0)):
                r=w[:16].double();v=x[b,t].double()
                if not torch.all((ref[b,t,:16].double()-r@v).abs()<=2e-5*(r.abs()@v.abs())+1e-7):
                    raise ValueError('BF16 projection mismatch')
            def sse(v):
                return torch.stack([(v[:,s].double()-ref[:,s].double()).square().sum((1,2))
                                    for s in (slice(16),slice(16,None))],dim=1).cpu().tolist()
            self.errors[i]=[sse(y),sse(alt)]
            return y
    return Gains


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    m=read(a.table/'manifest.json',a.manifest);nbytes=32*14336*4
    if (m['bytes']!=nbytes or m['gpu']!=GPU or m['mc1']!=PACK or
        m['sources']!={k:list(v) for k,v in SHARDS.items()} or len(m['layers'])!=32):raise ValueError('sidecar identity')
    cf=np.frombuffer(bound_bytes(a.table/'gain.f32',m['sha'],nbytes),'<f4').reshape(32,14336)
    if not np.isfinite(cf).all() or any(sha256(x.tobytes()).hexdigest()!=r['hash'] for x,r in zip(cf,m['layers'],strict=True)):
        raise ValueError('bad coefficient table')
    fit=read(a.fit_seal,SEAL)['panels']['fit']
    prior=read(a.previous_seal,PREVIOUS)['panels']['fit'];dev=read(a.dev_seal,DEV_SEAL)
    if (fit['file']!=PINS['fit'] or dev['panel']!=PROMPT_DEV or
        any(r['source']!=TRAIN_SHA for r in (dev,fit,prior)) or
        [len(r['starts']) for r in (dev,fit,prior)]!=[64,32,32]):raise ValueError('wrong calibration')
    separate(fit['starts'],dev['starts']);separate(fit['starts'],prior['starts'])
    ids=np.load(BytesIO(bound_bytes(a.panel,PINS['fit'],65536)),allow_pickle=False)
    if ids.shape!=(32,65) or ids.dtype!=np.int64 or ids.min()<0 or ids.max()>=32000:raise ValueError('wrong ids')
    a.arm='center'
    v,e=forward(a,ids,cg,idle,engine(a,cf))
    diagnostic=a.policy=='energy'
    if (len(e.errors),len(e.turnover),e.shadow)!=(32*diagnostic,32*diagnostic,None):
        raise ValueError('incomplete shadow computation')
    write(a.out/'result.json',dict(**v,policy=a.policy,panel=PINS['fit'],manifest=a.manifest,
        coeff_sha=m['sha'],coeff_bytes=e.cf.numel()*e.cf.element_size(),matched_sse=e.errors,
        turnover=e.turnover,diagnostic_bf16_bytes=32*4096*14336*2*diagnostic))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('policy',choices=('energy','gain','energy-last-gain','gain-last-energy'))
    for n in ('panel','fit_seal','previous_seal','dev_seal','model','packs','crc','maps','mc1','table','out'):
        p.add_argument(n,type=Path)
    p.add_argument('manifest');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
