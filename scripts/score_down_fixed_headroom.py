"""A qleaf-only donor or one fixed-route, full-model Mistral down intervention."""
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
from harpq import mixtral_wsl as wsl, qleaf, qswap, qgroup
from harpq.down_fixed_headroom import coupled,decode_tape
from harpq.down_generation import PACK
from harpq.lazy_experts import bound_bytes
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mlp_leaf_trade import DEV_SEAL,separate
from harpq.physical_cohort import PROMPT_DEV
from qgroup_study import GPU,write
from score_mlp_leaf_trade import Trade,forward,read


def engine(a,roster):
    bf=a.mode in ('exact','selected','omitted')
    owners=checkpoint(a.model,False) if bf else {}
    class Fixed(Trade):
        def __init__(self,*args):
            super().__init__(*args)
            self.down_stats={}

        def record(self,i,key,ids):
            if f'{i}-{key}' in self.routes:raise ValueError('duplicate tape')
            super().record(i,key,ids)
            if a.mode=='capture':
                with (a.out/'tapes'/f'{i}-{key}.u16').open('xb') as f:f.write(ids.tobytes())

        def mask(self,i,key,x,k):
            if a.mode=='capture':return super().mask(i,key,x,k)
            tag=f'{i}-{key}';row=roster['routes'][tag]
            shape=(32,64,k);size=2*32*64*k
            if row['shape']!=list(shape):raise ValueError('bad donor shape')
            raw=bound_bytes(a.tapes/f'{tag}.u16',row['sha'],size)
            p=self.maps[i] if key=='up' else None
            width,total=(32,448) if key=='up' else (64,224)
            ids,keep=decode_tape(raw,shape,total,width,p);self.record(i,key,ids)
            if self.routes[tag]!=row:raise ValueError('wrong packet ordering')
            mask=torch.from_numpy(np.ascontiguousarray(keep)).to(x.device)
            # Independently recover the physical addresses actually covered by the GPU mask.
            for b,t in ((0,63),(31,0)):
                m=mask[b,t].cpu().numpy()
                if p is not None:m=m[p]
                bands=m.reshape(total,width)
                if (not np.all(bands==bands[:,:1]) or
                    not np.array_equal(np.flatnonzero(bands[:,0]),np.sort(ids[b,t]))):
                    raise ValueError('fixed mask changed on device')
            return mask

        def down_output(self,n,x,mask,lo,delta):
            base=super().down_output(n,x,mask,lo,delta)
            if a.mode in ('capture','replay'):return base
            high=lo+delta
            if bf:
                with safe_open(owners[n],framework='pt',device='cpu') as shard:
                    src=shard.get_slice(n+'.weight')
                    if src.get_shape()!=[4096,14336] or src.get_dtype()!='BF16':raise ValueError('down weight')
                    ref=torch.empty_like(lo)
                    for r in range(0,4096,128):ref[r:r+128].copy_(src[r:r+128].float())
            if a.mode=='exact':y=linear(x,ref)
            elif a.mode=='selected':y=base+linear(x*mask,ref-high)
            elif a.mode=='omitted':y=base+linear(x*(~mask),ref-lo)
            elif a.mode=='full_upper':y=linear(x,high)
            else:raise ValueError('unknown intervention')
            for b,t in ((0,63),(31,0)):
                l,h=lo[:16].cpu().numpy(),high[:16].cpu().numpy()
                w=ref[:16].cpu().numpy() if bf else h
                q=x[b,t].cpu().numpy();m=mask[b,t].cpu().numpy()
                z=coupled(q,l,h,w,m)[a.mode]
                bound=np.maximum.reduce([np.abs(l),np.abs(h),np.abs(w)]).astype('f8')@np.abs(q)
                if np.any(np.abs(y[b,t,:16].cpu().numpy()-z)>2e-5*bound+1e-7):
                    raise ValueError('explicit FP64 hybrid mismatch')
            if n in self.down_stats:raise ValueError('duplicate projection')
            # Matched-input differences between the actual returned tensor and the frozen shadow.
            stats=[[float((y[:,s].double()-base[:,s].double()).square().sum()),float(y[:,s].double().square().sum())]
                   for s in (slice(16),slice(16,None))]
            if not np.isfinite(stats).all() or np.min(stats)<=0:raise ValueError('missing numerical intervention')
            self.down_stats[n]=stats
            return y
    return Fixed


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    fit=read(a.fit_seal,qleaf.SEAL)['panels']['fit']
    others=[read(path,src.SEAL)['panels']['fit'] for path,src in ((a.swap,qswap),(a.group,qgroup))]
    dev=read(a.dev,DEV_SEAL)
    if (fit['file']!=qleaf.PINS['fit'] or len(fit['starts'])!=32 or dev['panel']!=PROMPT_DEV or
        [len(r['starts']) for r in (*others,dev)]!=[32,32,64] or
        any(r['source']!=TRAIN_SHA for r in (fit,*others,dev))):raise ValueError('fit identity')
    for r in (*others,dev):separate(fit['starts'],r['starts'])
    ids=np.load(BytesIO(bound_bytes(a.panel,qleaf.PINS['fit'],65536)),allow_pickle=False)
    if ids.shape!=(32,65) or ids.dtype!=np.int64 or ids.min()<0 or ids.max()>=32000:raise ValueError('ids')
    if a.mode=='capture':
        if a.tapes or a.pin:raise ValueError('capture takes no donor')
        (a.out/'tapes').mkdir();roster=None
    else:
        if not a.tapes or not a.pin:raise ValueError('missing donor')
        roster=read(a.tapes/'roster.json',a.pin)
        if (roster['panel'],roster['mc1'],roster['map'])!=(qleaf.PINS['fit'],PACK,qswap.MAP):
            raise ValueError('wrong tape source')
    a.arm='center';v,e=forward(a,ids,cg,idle,engine(a,roster))
    if a.mode=='capture':
        write(a.out/'tapes/roster.json',dict(panel=qleaf.PINS['fit'],map=qswap.MAP,mc1=PACK,routes=e.routes))
    elif e.routes!=roster['routes']:raise ValueError('incomplete fixed-tape traversal')
    bf=a.mode in ('exact','selected','omitted')
    write(a.out/'result.json',dict(**v,mode=a.mode,panel=qleaf.PINS['fit'],roster=a.pin,matched=e.down_stats,
           bf_bytes=32*4096*14336*2*bf,all_upper=a.mode=='full_upper'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('capture','replay','exact','selected','omitted','full_upper'))
    for n in ('panel','fit_seal','swap','group','dev','model','packs','crc','maps','mc1','out'):
        p.add_argument(n,type=Path)
    p.add_argument('--tapes',type=Path);p.add_argument('--pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
