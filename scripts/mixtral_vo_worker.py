"""Offline held-out block-zero worker. The native arms never receive a checkpoint path."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer, MixtralRotaryEmbedding

from audit_mistral_quality import IDS_SHA
from harpq.blind_dense import PROMPTS
from harpq.checkpoint_block import ATTN, BASE, SHARED, checkpoint_calls, expert_names
from harpq.integrity import sha256_file
from harpq.lazy_experts import LazyExperts, bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mixtral_plan import FIRST,FIRST_SHA,FIRST_SIZE
from harpq.mixtral_vo import FAST_LIB, panel, stage
from harpq.mixtral_phase import ARMS, GROUPS, depths, read_panel
from harpq import mixtral_horizon as horizon
from harpq import mixtral_wsl as wsl
from harpq.moe_demand import group_options
from harpq.streamed_expert import GuardedMixtralMoE, RoutedPacketLinear
from harpq.streamed_tinyllama import PacketLinear
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from mixtral_panel_inputs import LIB,RECEIPT,TABLE,select_ids
from prepare_mixtral_block import dump,require
from run_mixtral_block import dense_package,forward,set_weight,setup


def source(block,layout,shared,ids,a):
    require(a.shard.name==FIRST and a.shard.stat().st_size==FIRST_SIZE and
            sha256_file(a.shard)==FIRST_SHA,'wrong original shard')
    with safe_open(a.shard,framework='pt',device='cpu') as f:
        emb=f.get_slice('model.embed_tokens.weight')
        require(emb.get_dtype()=='BF16' and emb.get_shape()==[32000,4096],'wrong embedding')
        rows=torch.cat([emb[i:i+1].float() for i in ids.ravel().tolist()]).reshape(*ids.shape,-1)
        for n in layout:
            w=f.get_tensor(n+'.weight')
            require(w.dtype==torch.bfloat16 and tuple(w.shape)==tuple(layout[n]),'bad BF16 matrix')
            if n in SHARED:require(torch.equal(w.float(),shared[n+'.weight']),'wrong shared tensor')
            block.get_submodule(n.removeprefix(BASE)).weight=torch.nn.Parameter(w.cuda(),requires_grad=False)
    a.inputs.mkdir(mode=0o700)
    np.save(a.inputs/'rows.npy',rows.numpy(),allow_pickle=False)
    dump(a.inputs/'meta.json',dict(rows=sha256_file(a.inputs/'rows.npy'),ids=ids.tolist(),shard=FIRST_SHA))
    return rows


def bind(block,layout,receipt,a,stack,p,*,receipt_pin=RECEIPT,table_pin=TABLE,retain_layer=False,e6_fit=False,cache_factory=None):
    options=group_options(a.package,receipt_pin,'demand-stage',table_pin)
    def open_group(path):
        if cache_factory is not None:
            require(retain_layer and not e6_fit,'conflicting packet cache policy')
            return cache_factory(a.library,path,options(path))
        slots=(256 if path.name=='attention' else 576) if retain_layer else 0
        if e6_fit and retain_layer and path.name=='expert-6':
            slots=864
        return ProjectionSession(a.library,path,slots*262144,0,**options(path))
    att=stack.enter_context(open_group(a.package/'attention'))
    experts=stack.enter_context(LazyExperts(a.package/'experts',receipt['catalog'],torch.cuda.current_device(),
                                            open_group,capacity=8 if retain_layer else 2))
    def owner(session):
        return SimpleNamespace(session=session,prefix=2,prefill=True,names=[],counts=Counter(),memory=Counter())
    sa,se=owner(att),owner(experts)
    sa.matrix_prefixes={n:stage(n,p) for n in ATTN}
    for n in layout:
        if n in SHARED:continue
        parent,leaf=n.removeprefix(BASE).rsplit('.',1)
        layer=PacketLinear(n,*layout[n],sa) if n in ATTN else RoutedPacketLinear(n,*layout[n],se)
        setattr(block.get_submodule(parent),leaf,layer)
    require(set(dict(block.named_parameters()))=={n.removeprefix(BASE)+'.weight' for n in SHARED}
            and not any(experts.opens),'eager weights on streamed arm')
    block.block_sparse_moe=GuardedMixtralMoE(block.block_sparse_moe,experts)
    return sa,se


class DenseSplit(torch.nn.Module):
    """One causal full-sequence oracle: select V/O weight by input position."""
    def __init__(self,high,low,length):
        super().__init__()
        self.high,self.low=high,low
        self.length=length

    def forward(self,x):
        require(x.ndim==3 and x.shape[:2]==(1,self.length),'wrong phase-oracle shape')
        return torch.cat((torch.nn.functional.linear(x[:,:6],self.high),
                          torch.nn.functional.linear(x[:,6:],self.low)),dim=1)


def dense_attention(block,folder,layout,crc,hi,lo,length):
    if hi!=lo:
        dense_package(block,folder,ATTN,dict(zip(ATTN,(2,2,lo,lo))),layout,crc)
        lower=[block.get_submodule(n.removeprefix(BASE)).weight for n in ATTN[2:]]
    dense_package(block,folder,ATTN,dict(zip(ATTN,(2,2,hi,hi))),layout,crc)
    if hi!=lo:
        for n,w in zip(ATTN[2:],lower,strict=True):
            par,leaf=n.removeprefix(BASE).rsplit('.',1)
            setattr(block.get_submodule(par),leaf,DenseSplit(block.get_submodule(n.removeprefix(BASE)).weight,w,length))


@torch.inference_mode()
def run(a):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    identity={}
    if a.wsl_gpu:
        require(a.long_decode and a.mode!='clock','invalid WSL protocol')
        identity=dict(profile=wsl.PROFILE,wsl_gpu=wsl.verify_cuda_mask(a.wsl_gpu))
        require(torch.cuda.device_count()==1 and torch.__version__=='2.7.1+cu126','wrong WSL torch runtime')
    device_settings()
    trace,clock,bf16=(a.mode==m for m in ('trace','clock','bf16'))
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090' and torch.cuda.is_bf16_supported()
            and (a.shard is not None)==bf16 and (a.p==0)==bf16,'wrong device or mode')
    if clock:require(re.search(r'^TracerPid:\s+0$',Path('/proc/self/status').read_text(),re.M),'traced clock')
    lib=sha256_file(a.library)
    require(lib==(wsl.TRACE_SHA if a.wsl_gpu else FAST_LIB if clock else LIB),'changed library')
    phase=a.phase_panel is not None
    require(not a.long_decode or (phase and not clock and (bf16 or a.p in horizon.ARMS)),
            'long fidelity panel requires BF16, dense or traced phase arm')
    if phase:
        require((a.p in ARMS or bf16) and a.prompts is None and a.old is None,'invalid phase arm')
        ids=read_panel(a.phase_panel,long_decode=a.long_decode)
        hi,lo=divmod(a.p,10)
    else:
        require(a.p in (0,2,3,4) and a.prompts and a.old and sha256_file(a.prompts)==PROMPTS
                and sha256_file(a.old)==IDS_SHA,'changed prior panel or arm')
        ids=panel(np.load(a.prompts,allow_pickle=False),select_ids(np.load(a.old,allow_pickle=False)))
        hi=lo=a.p
    receipt,cfg,layout,shared,catalog=setup(SimpleNamespace(package=a.package,kind='pretrained',receipt_sha=RECEIPT))
    with torch.device('meta'):block=MixtralDecoderLayer(cfg,layer_idx=0)
    rotary=MixtralRotaryEmbedding(cfg,device='cuda')
    a.out.mkdir(mode=0o700)
    if bf16:
        x=source(block,layout,shared,ids,a)
    else:
        for n in SHARED:set_weight(block,n,shared[n+'.weight'],layout)
        meta=json.loads((a.inputs/'meta.json').read_bytes())
        require(meta['ids']==ids.tolist() and meta['shard']==FIRST_SHA and
                meta['rows']==sha256_file(a.inputs/'rows.npy'),'wrong frozen embeddings')
        x=torch.from_numpy(np.load(a.inputs/'rows.npy',allow_pickle=False))
    require(x.shape==(*ids.shape,4096) and x.dtype==torch.float32 and x.isfinite().all(),'invalid panel')
    x=x.cuda().to(torch.bfloat16 if bf16 else torch.float32)
    reports=[]
    with ExitStack() as stack:
        if trace or clock:
            sa,se=bind(block,layout,receipt,a,stack,hi)
        elif not bf16:
            crc=native_checksum(a.library)
            # Independent of the native scheduler; Q/K and all experts stay at W4.
            dense_attention(block,a.package/'attention',layout,crc,hi,lo,ids.shape[1])
            for e in range(8):
                path=a.package/'experts'/f'expert-{e}'
                bound_bytes(path/'manifest.json',catalog[e]['manifest_sha256'],65536)
                dense_package(block,path,expert_names(e),2,layout,crc)
        block.eval()
        for i,z in enumerate(x.split(1)):
            clocks=[];steps=[]
            def check(routes,_):
                expected=[n for n,_ in checkpoint_calls(routes)]
                require(sa.names+se.names==expected,'unexpected projection or routing')
                step={}
                for label,state in [('att',sa),('expert',se)]:
                    require(not any(state.counts[k] for k in ('fallback_projections','discarded_chunks','ram_hits','gpu_hits')),
                            'fallback or payload hit')
                    step[label]={k:state.counts[k] for k in ('requests','ssd_physical','weight_h2d')}
                    state.names.clear();state.counts.clear()
                steps.append(step)
            if trace:print('harpq_vo_case',a.p,i,file=sys.stderr,flush=True)
            groups=[z.shape[1]] if a.mode=='dense' else horizon.GROUPS if a.long_decode else GROUPS if phase else [3,1]
            def switch(pos):
                sa.matrix_prefixes={n:stage(n,depths(a.p,pos,z.shape[1])) for n in ATTN}
            values=forward(block,rotary,cfg,z,groups,check if trace or clock else None,
                           a.p if trace else None,clocks if clock else None,
                           switch if phase and (trace or clock) else None)
            require(all(np.isfinite(v).all() for v in values.values()),'nonfinite output')
            hashes={k:sha256(v.tobytes()).hexdigest() for k,v in values.items()}
            if not clock:np.savez(a.out/f'{i}.npz',**values)
            reports.append(dict(hashes=hashes,steps=steps,clocks=clocks))
    dump(a.out/'report.json',dict(mode=a.mode,p=a.p,lib=lib,panel=sha256_file(a.inputs/'meta.json'),
         receipt=RECEIPT,device=torch.cuda.get_device_name(),torch=torch.__version__,data=reports,**identity))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('bf16','dense','trace','clock'))
    p.add_argument('p',type=int,choices=(0,2,3,4,*ARMS))
    p.add_argument('--long-decode',action='store_true')
    p.add_argument('--wsl-gpu',type=wsl.full_gpu)
    for key in ('package','library','old','prompts','inputs','out','shard','phase-panel'):
        p.add_argument('--'+key,type=Path,required=key in ('package','library','inputs','out'))
    run(p.parse_args())
