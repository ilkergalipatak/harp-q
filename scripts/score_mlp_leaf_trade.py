"""Full-model Mistral numerical screen on a sealed 32-window training fit only."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear, silu

from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import read_matrix
from harpq.down_generation import PACK, checked_down
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_device import expand
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cells import decode
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import names, SHARDS
from harpq.mlp_leaf_trade import ARMS, DEV_SEAL, select, separate
from harpq.physical_cohort import PROMPT_DEV
from harpq.qgroup import SEAL, PINS
from harpq.qlang import layout
from harpq.qswap import MAP
from qgroup_study import CRC, GPU, MANIFEST, write
from qlang_model import Engine, attach_model, score_windows


def read(p,h,limit=1<<20):
    return json.loads(bound_bytes(p,h,limit))


class Trade(Engine):
    def physical_order(self,i,key):
        return self.maps[i] if key=='up' else None

    def mask(self,i,key,x,k):
        p=self.physical_order(i,key)
        width=32 if key=='up' else 64
        order=None if p is None else torch.from_numpy(p.astype('i8')).to(x.device)
        v=x if order is None else x.index_select(-1,order)
        energy=v.double().reshape(32,64,-1,width).square().sum(-1)
        if not torch.isfinite(energy).all():raise ValueError('nonfinite band energy')
        ranked=torch.argsort(energy,dim=-1,descending=True,stable=True)[...,:k]
        mask=torch.zeros_like(energy,dtype=torch.bool).scatter_(-1,ranked,True).repeat_interleave(width,-1)
        if order is not None:mask=mask.index_select(-1,torch.argsort(order))
        ids=ranked.cpu().numpy().astype('<u2')
        for b,t in ((0,63),(31,0)):
            ri,rm=select(x[b,t:t+1].cpu().numpy(),width,k,p)
            if not (np.array_equal(ri[0],ids[b,t]) and np.array_equal(rm[0],mask[b,t].cpu().numpy())):
                raise ValueError('independent route mismatch')
        self.record(i,key,ids)
        return mask

    def record(self,i,key,ids):
        self.routes[f'{i}-{key}']=dict(shape=list(ids.shape),sha=sha256(ids.tobytes()).hexdigest(),
                                       last=ids[0,63].tolist())

    def observe_parent(self,name,row,parts,low):
        """Optional diagnostic hook, never given bytes from the upper stage."""
        pass

    def linear(self,n,x,arm):
        i=int(n.split('.')[2])
        if arm not in ARMS or x.shape[:2]!=(32,64):raise ValueError('bad fit input')
        up,down=ARMS[arm]
        if n.endswith('.up_proj'):
            if self.gate is None or self.gate[0]!=i:raise ValueError('gate/up order')
            mask=self.mask(i,'up',self.gate[1],up);self.gate=None
            y=self.apply(n,x,(2,3))
            return torch.where(mask,y[3],y[2])
        if self.gate is not None:raise ValueError('stale gate')
        if n.endswith('.gate_proj'):
            y=self.apply(n,x,(3,))[3];self.gate=(i,silu(y))
            return y
        if n not in self.down:return self.apply(n,x,(4,))[4]
        d=4 if i in (1,24,29,30) else 3
        mask=self.mask(i,'down',x,down)
        lo=x.new_empty((4096,14336));delta=torch.empty_like(lo)
        seen=[]
        for row,parts,cost in read_matrix(self.pack,wire_name(n),self.down[n],d,self.crc):
            low=expand(parts[:-1],14336,self.shifts);high=expand(parts,14336,self.shifts)
            if len(parts)!=d or (row==0 and any(not np.array_equal(w.cpu().numpy(),decode(s,14336))
                    for w,s in ((high,parts),(low,parts[:-1])))):raise ValueError('down witness')
            self.observe_parent(n,row,parts[:-1],low)
            lo[row:row+128]=low;delta[row:row+128]=high-low;self.read+=cost;seen.append(row)
        if seen!=list(range(0,4096,128)):raise ValueError('missing stripe')
        return self.down_output(n,x,mask,lo,delta)

    def down_output(self,n,x,mask,lo,delta):
        y=linear(x,lo)+linear(x*mask,delta)
        for b,t in ((0,63),(31,0)):
            mat=lo[:16].double()+delta[:16].double()*mask[b,t];z=x[b,t].double()
            if not torch.all((y[b,t,:16].double()-mat@z).abs()<=2e-5*(mat.abs()@z.abs())+1e-7):
                raise ValueError('independent hybrid projection mismatch')
        return y


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    fit=read(a.fit_seal,SEAL)['panels']['fit'];dev=read(a.dev_seal,DEV_SEAL)
    if (fit['file'],fit['source'],dev['panel'],dev['source'])!=(PINS['fit'],TRAIN_SHA,PROMPT_DEV,TRAIN_SHA):
        raise ValueError('not the original training windows')
    if len(fit['starts'])!=32 or len(dev['starts'])!=64:raise ValueError('incomplete exclusion')
    separate(fit['starts'],dev['starts'])
    ids=np.load(BytesIO(bound_bytes(a.panel,PINS['fit'],65536)),allow_pickle=False)
    if ids.shape!=(32,65) or ids.dtype!=np.int64 or ids.min()<0 or ids.max()>=32000:raise ValueError('fit IDs')
    evidence,_=forward(a,ids,cg,idle)
    write(a.out/'result.json',dict(panel=PINS['fit'],fit_seal=SEAL,dev_seal=DEV_SEAL,**evidence))


@torch.inference_mode()
def forward(a,ids,cg,idle,factory=Trade,*,attach=attach_model):
    """Evaluate a previously authenticated fit. Panel admission is owned by each caller."""
    m=read(a.packs/'manifest.json',MANIFEST);idx=m['matrices'];dw=read(a.mc1/'manifest.json',PACK)
    if (m['format']!='HQRA0001' or set(idx)!=names(True)[0] or sha256_file(a.crc)!=CRC or
        dw['format']!='MC1' or dw['original']!=MANIFEST or m['shards']!=dw['shards'] or
        m['shards']!={k:list(v) for k,v in SHARDS.items()}):raise ValueError('wrong model or pack')
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    e=factory(a.packs,idx,native_checksum(a.crc));e.down=checked_down(idx,dw['matrices']);e.pack=a.mc1;e.routes={}
    with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as maps:
        for i,(p,s) in enumerate(zip(maps['p'],maps['s'],strict=True)):
            layout(p,s,14336,924);e.maps[i]=p.copy()
    net,state,order,_,_=attach(a.model,idx,e);state.prefix=a.arm
    y=net(input_ids=torch.from_numpy(ids[:,:64].copy()).cuda(),use_cache=False)
    if (state.names!=order or len(order)!=224 or len(e.routes)!=64 or e.gate is not None or
        y.past_key_values is not None or y.logits.shape!=(32,64,32000) or e.read!=5880938496):
        raise ValueError('incomplete or unmatched forward')
    losses=score_windows(y.logits,ids,per_target=True)
    events=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    if events['oom']!='0' or events['oom_kill']!='0':raise ValueError('invalid memory admission')
    return dict(arm=a.arm,
        map=MAP,original=MANIFEST,mc1=PACK,gpu=GPU,idle=idle,scope=cg.name,peak=int((cg/'memory.peak').read_text()),
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),calls=len(order),events=events,
        model_stage_bytes=e.read,routes=e.routes,target_losses=losses),e


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=ARMS)
    for n in ('panel','fit_seal','dev_seal','model','packs','crc','maps','mc1','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
