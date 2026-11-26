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
        rows=torch.cat([emb[i:i+1].float() for i in ids.ravel().tolist()]).reshape(len(ids),4,-1)
        for n in layout:
            w=f.get_tensor(n+'.weight')
            require(w.dtype==torch.bfloat16 and tuple(w.shape)==tuple(layout[n]),'bad BF16 matrix')
            if n in SHARED:require(torch.equal(w.float(),shared[n+'.weight']),'wrong shared tensor')
            block.get_submodule(n.removeprefix(BASE)).weight=torch.nn.Parameter(w.cuda(),requires_grad=False)
    a.inputs.mkdir(mode=0o700)
    np.save(a.inputs/'rows.npy',rows.numpy(),allow_pickle=False)
    dump(a.inputs/'meta.json',dict(rows=sha256_file(a.inputs/'rows.npy'),ids=ids.tolist(),shard=FIRST_SHA))
    return rows


def bind(block,layout,receipt,a,stack):
    options=group_options(a.package,RECEIPT,'demand-stage',TABLE)
    def open_group(path):
        return ProjectionSession(a.library,path,0,0,**options(path))
    att=stack.enter_context(open_group(a.package/'attention'))
    experts=stack.enter_context(LazyExperts(a.package/'experts',receipt['catalog'],torch.cuda.current_device(),open_group))
    def owner(session):
        return SimpleNamespace(session=session,prefix=2,prefill=True,names=[],counts=Counter(),memory=Counter())
    sa,se=owner(att),owner(experts)
    sa.matrix_prefixes={n:stage(n,a.p) for n in ATTN}
    for n in layout:
        if n in SHARED:continue
        parent,leaf=n.removeprefix(BASE).rsplit('.',1)
        layer=PacketLinear(n,*layout[n],sa) if n in ATTN else RoutedPacketLinear(n,*layout[n],se)
        setattr(block.get_submodule(parent),leaf,layer)
    require(set(dict(block.named_parameters()))=={n.removeprefix(BASE)+'.weight' for n in SHARED}
            and not any(experts.opens),'eager weights on streamed arm')
    block.block_sparse_moe=GuardedMixtralMoE(block.block_sparse_moe,experts)
    return sa,se


@torch.inference_mode()
def run(a):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    device_settings()
    trace,clock,bf16=(a.mode==m for m in ('trace','clock','bf16'))
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090' and torch.cuda.is_bf16_supported()
            and (a.shard is not None)==bf16 and (a.p==0)==bf16,'wrong device or mode')
    if clock:require(re.search(r'^TracerPid:\s+0$',Path('/proc/self/status').read_text(),re.M),'traced clock')
    lib=sha256_file(a.library)
    require(lib==(FAST_LIB if clock else LIB) and sha256_file(a.prompts)==PROMPTS
            and sha256_file(a.old)==IDS_SHA,'changed library or panel source')
    ids=panel(np.load(a.prompts,allow_pickle=False),select_ids(np.load(a.old,allow_pickle=False)))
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
    require(x.shape==(13,4,4096) and x.dtype==torch.float32 and x.isfinite().all(),'invalid panel')
    x=x.cuda().to(torch.bfloat16 if bf16 else torch.float32)
    reports=[]
    with ExitStack() as stack:
        if trace or clock:
            sa,se=bind(block,layout,receipt,a,stack)
        elif not bf16:
            crc=native_checksum(a.library)
            # Independent of the native scheduler; Q/K and all experts stay at W4.
            dense_package(block,a.package/'attention',ATTN,dict(zip(ATTN,(2,2,a.p,a.p))),layout,crc)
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
            values=forward(block,rotary,cfg,z,[4] if a.mode=='dense' else [3,1],
                check if trace or clock else None,a.p if trace else None,clocks if clock else None)
            require(all(np.isfinite(v).all() for v in values.values()),'nonfinite output')
            hashes={k:sha256(v.tobytes()).hexdigest() for k,v in values.items()}
            if not clock:np.savez(a.out/f'{i}.npz',**values)
            reports.append(dict(hashes=hashes,steps=steps,clocks=clocks))
    dump(a.out/'report.json',dict(mode=a.mode,p=a.p,lib=lib,panel=sha256_file(a.inputs/'meta.json'),
         receipt=RECEIPT,device=torch.cuda.get_device_name(),torch=torch.__version__,data=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('bf16','dense','trace','clock'))
    p.add_argument('p',type=int,choices=(0,2,3,4))
    for key in ('package','library','old','prompts','inputs','out','shard'):
        p.add_argument('--'+key,type=Path,required=key!='shard')
    run(p.parse_args())
