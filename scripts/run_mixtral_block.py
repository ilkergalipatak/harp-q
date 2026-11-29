"""Complete checkpoint-named block: native 3+1 decode, packed dense 4-row oracle or original weights."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
import sys
from time import perf_counter_ns
from pathlib import Path
from types import MethodType,SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import MixtralConfig
from transformers.cache_utils import DynamicCache
from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer,MixtralRotaryEmbedding

from harpq.checkpoint_block import BASE,ATTN,SHARED,TOKEN_IDS,checkpoint_calls,expert_names
from harpq.chunk_codec import reassemble_chunks
from harpq.chunk_container import ChunkedContainerReader
from harpq.integrity import sha256_file
from harpq.lazy_experts import LazyExperts,bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mixtral_plan import validate_block_source
from harpq.moe_demand import group_options
from harpq.quantization import dequantize_prefix
from harpq.streamed_expert import GuardedMixtralMoE,RoutedPacketLinear
from harpq.streamed_tinyllama import PacketLinear
from harpq.torch_projection import ProjectionSession
from check_routed_experts import CountedSession,block_bytes
from mistral_mixed_inputs import device_settings
from prepare_mixtral_block import dump,geometry,require,source_info


def setup(a):
    d=a.package
    r=json.loads(bound_bytes(d/'receipt.json',a.receipt_sha,65536))
    cfg_dict=json.loads(bound_bytes(d/'config.json',r['config_sha256'],65536))
    validate_block_source(a.kind,r,cfg_dict);layout=geometry(cfg_dict)
    cfg=MixtralConfig.from_dict(cfg_dict);cfg._attn_implementation='eager'
    # Validate only top-level catalogs here. An unselected expert need not exist.
    group=json.loads(bound_bytes(d/'experts/expert-set.json',r['catalog'],65536))['experts']
    require([v['matrices'] for v in group]==[list(expert_names(i)) for i in range(8)],'wrong expert namespace')
    attention=json.loads(bound_bytes(d/'attention/manifest.json',r['attention'],65536))
    require({v['id']:tuple(v['original_shape']) for v in attention['matrices']}==
            {n:layout[n] for n in ATTN},'wrong attention package')
    require(sha256_file(d/'shared.safetensors')==r['shared'],'wrong shared payload')
    shared=load_file(d/'shared.safetensors')
    require(set(shared)=={'input_rows',*(n+'.weight' for n in SHARED)} and
            tuple(shared['input_rows'].shape)==(4,cfg.hidden_size) and
            all(t.dtype==torch.float32 and t.isfinite().all().item() for t in shared.values()),'bad shared values')
    return r,cfg,layout,shared,group


def set_weight(block,n,w,layout):
    require(tuple(w.shape)==layout[n] and w.dtype==torch.float32,'bad projection geometry')
    block.get_submodule(n.removeprefix(BASE)).weight=torch.nn.Parameter(w.cuda(),requires_grad=False)


def dense_package(block,folder,names,p,layout,crc):
    with ChunkedContainerReader(folder,checksum=crc) as src:
        require(set(src.layouts)==set(names),'unexpected oracle package')
        for n in names:
            l=src.layout(n)
            depth=p[n] if isinstance(p,dict) else p
            q=reassemble_chunks(l,{(s,c):src.read_chunk(n,s,c) for s in range(depth) for c in range(l.chunk_count)},prefix=depth)
            set_weight(block,n,torch.from_numpy(dequantize_prefix(q,depth)),layout)


def all_experts_forward(moe,hidden):
    """Traffic control only: compute every expert for all rows, then apply the actual top-2 gate."""
    require(not moe.training and moe.num_experts==8 and moe.top_k==2,'wrong all-experts control')
    x=hidden.reshape(-1,moe.hidden_dim)
    logits=moe.gate(x)
    weights,chosen=logits.softmax(-1,dtype=torch.float32).topk(2,dim=-1)
    weights=weights/weights.sum(-1,keepdim=True)
    out=torch.zeros_like(x)
    for e,expert in enumerate(moe.experts):
        y=expert(x)
        rows,rank=torch.where(chosen==e)
        out.index_add_(0,rows,y[rows]*weights[rows,rank,None])
    return out.reshape_as(hidden),logits


def forward(block,rotary,cfg,x,groups,check=None,witness_prefix=None,elapsed_ns=None,before_group=None,
            *,return_device_hidden=False):
    require(x.dtype in (torch.float32,torch.bfloat16) and
            (elapsed_ns is None or witness_prefix is None),'invalid block timing or dtype')
    cache=DynamicCache();pos=0;h=[];router=[];top=[];old=None
    for size in groups:
        if before_group is not None:before_group(pos)
        z=x[:,pos:pos+size].contiguous();t=torch.arange(pos,pos+size,device=x.device)
        mask=torch.zeros((size,pos+size),device=x.device,dtype=x.dtype).masked_fill_(
            torch.arange(pos+size,device=x.device)[None,:]>t[:,None],torch.finfo(x.dtype).min)[None,None]
        if witness_prefix is not None:
            print('harpq_moe_begin',witness_prefix,pos,file=sys.stderr,flush=True)
            before=block_bytes()
        if elapsed_ns is not None:
            torch.cuda.synchronize();start=perf_counter_ns()
        y,logits=block(z,attention_mask=mask,position_ids=t[None],cache_position=t,
                       past_key_value=cache,use_cache=True,output_router_logits=True,
                       position_embeddings=rotary(z,t[None]))
        if elapsed_ns is not None:
            torch.cuda.synchronize();elapsed_ns.append(perf_counter_ns()-start)
        ids=logits.softmax(-1,dtype=torch.float32).topk(2,dim=-1).indices
        pos+=size;k,v=cache.key_cache[0],cache.value_cache[0]
        require(cache.get_seq_length()==pos and k.shape==v.shape==(1,cfg.num_key_value_heads,pos,
                cfg.hidden_size//cfg.num_attention_heads) and all(t.is_cuda and t.dtype==x.dtype
                for t in (k,v,y,logits)), 'KV not active on CUDA or incorrect shape')
        if old is not None:
            require(torch.equal(k[:,:,:-size],old[0]) and torch.equal(v[:,:,:-size],old[1]),'prior KV overwritten')
        if pos<x.shape[1]:old=(k.clone(),v.clone())  # verification only, on device
        if check:
            routes=ids.tolist()
            block_delta=None
            if witness_prefix is not None:
                block_delta=block_bytes()-before
                print('harpq_moe_end',witness_prefix,pos-size,file=sys.stderr,flush=True)
            check(routes,block_delta)
        h.append(y[0]);router.append(logits);top.append(ids)
    hidden=torch.cat(h)
    values={k:(v.float() if v.dtype==torch.bfloat16 else v).detach().cpu().numpy() for k,v in dict(hidden=hidden,router=torch.cat(router),
             top2=torch.cat(top),key=cache.key_cache[0],value=cache.value_cache[0]).items()}
    return (values,hidden.unsqueeze(0)) if return_device_hidden else values


def run(a):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
    r,cfg,layout,shared,expert_catalog=setup(a);d=a.package
    require((a.mode=='original')==(a.shard is not None and a.metadata is not None),'unexpected/missing raw source')
    if a.mode!='original':require(a.shard is None and a.metadata is None,'shard forbidden on packed path')
    data={};crc=native_checksum(a.library)
    packed=a.mode in ('stream','all-experts')
    protected=getattr(a,'protect_current',False)
    require(not protected or a.mode=='stream','protection requires native selected-expert routing')
    opening=getattr(a,'opening','stage')
    pin=getattr(a,'demand_set_sha256',None)
    if not packed and (opening!='stage' or pin is not None):raise ValueError('opening policy requires native block')
    options=group_options(d,a.receipt_sha,opening,pin)
    panel=getattr(a,'panel',None)
    panel_pin=getattr(a,'panel_sha',None)
    panel_ids=getattr(a,'panel_ids',None)
    prefix=getattr(a,'panel_prefix',None)
    if panel is not None:
        from mixtral_panel_inputs import LIB, RECEIPT, TABLE, load_panel
        require(panel_pin and panel_ids and a.kind=='pretrained' and a.receipt_sha==RECEIPT and
                sha256_file(a.library)==LIB and
                ((a.mode=='original' and prefix==0) or (a.mode in ('stream','oracle') and prefix in (1,2,3,4)))
                and (not packed or (protected and opening=='demand-stage' and pin==TABLE and a.io_witness)),
                'panel requires bound inputs, fixed prefix and verified native routing')
        ids,rows=load_panel(panel,panel_pin,panel_ids)
        panel_rows=torch.from_numpy(rows)
    elif any(v is not None for v in (panel_pin,panel_ids,prefix)):
        raise ValueError('incomplete panel arguments')
    a.out.mkdir(mode=0o700)
    witness=getattr(a,'io_witness',False)
    require(not witness or packed,'I/O witness requires native packet execution')
    if a.mode=='original':
        _,keys,digest=source_info(a.kind,a.metadata,a.shard);require(digest==r['shard_sha256'],'wrong original source')
    def native(path):return ProjectionSession(a.library,path,0,0,**options(path))
    with torch.inference_mode():
        x=shared['input_rows'].cuda()[None];rotary=MixtralRotaryEmbedding(cfg,device='cuda')
        for p in ([prefix] if panel is not None else [0] if a.mode=='original' else range(1,5)):
            with torch.device('meta'):block=MixtralDecoderLayer(cfg,layer_idx=0)
            for n in SHARED:set_weight(block,n,shared[n+'.weight'],layout)
            steps=[]
            with ExitStack() as stack:
                if packed:
                    attention=CountedSession(stack.enter_context(native(d/'attention')))
                    lazy=stack.enter_context(LazyExperts(d/'experts',r['catalog'],torch.cuda.current_device(),native))
                    moe=CountedSession(lazy)
                    # Shared chronological ledger: an out-of-order cross-group call must be detectable.
                    moe.calls=attention.calls
                    moe.block_deltas=attention.block_deltas
                    state=lambda session:SimpleNamespace(session=session,prefill=True,prefix=p,names=[],counts=Counter(),memory=Counter())
                    sa,se=state(attention),state(moe)
                    for n in (*ATTN,*(n for e in range(8) for n in expert_names(e))):
                        parent,leaf=n.removeprefix(BASE).rsplit('.',1)
                        linear=PacketLinear(n,*layout[n],sa) if n in ATTN else RoutedPacketLinear(n,*layout[n],se)
                        setattr(block.get_submodule(parent),leaf,linear)
                    require(set(dict(block.named_parameters()))=={n.removeprefix(BASE)+'.weight' for n in SHARED}
                            and not any(lazy.opens),'eager expert load or dense model parameter')
                    if a.mode=='all-experts':
                        module=block.block_sparse_moe
                        module.forward=MethodType(all_experts_forward,module)
                    if protected:block.block_sparse_moe=GuardedMixtralMoE(block.block_sparse_moe,lazy)
                elif a.mode=='oracle':
                    dense_package(block,d/'attention',ATTN,p,layout,crc)
                    for e in range(8):
                        sub=d/'experts'/f'expert-{e}';bound_bytes(sub/'manifest.json',expert_catalog[e]['manifest_sha256'],65536)
                        dense_package(block,sub,expert_names(e),p,layout,crc)
                else:
                    with safe_open(a.shard,framework='pt',device='cpu') as src:
                        require(set(src.keys())==keys,'bad original inventory')
                        for n in layout:
                            w=src.get_tensor(n+'.weight').float()
                            if n in SHARED:require(torch.equal(shared[n+'.weight'],w),'shared weight differs from raw')
                            set_weight(block,n,w,layout)
                        rows=src.get_slice('model.embed_tokens.weight')
                        require(torch.equal(torch.cat([rows[i:i+1].float() for i in TOKEN_IDS]),x[0].cpu()),'input embedding differs')
                        if panel is not None:
                            raw=torch.cat([rows[i:i+1].float() for i in ids.ravel().tolist()])
                            require(torch.equal(raw.reshape_as(panel_rows),panel_rows),'panel embedding differs from shard')
                def check(ids,block_delta):
                    calls=attention.calls.copy()
                    require([(c['name'],c['rows']) for c in calls]==checkpoint_calls(ids,all_experts=a.mode=='all-experts') and all(
                            c['effective']==p and not any(c[k] for k in ('stop','discarded','activation_d2h','activation_h2d',
                            'gpu_hits','ram_hits')) for c in calls),'unexpected routed execution')
                    steps.append(dict(routes=ids,calls=calls,opens=lazy.opens.copy()))
                    if witness:steps[-1].update(block_reads=block_delta,per_call_block_reads=attention.block_deltas.copy())
                    attention.block_deltas.clear()
                    attention.calls.clear();moe.calls.clear()
                block.eval()
                samples=[]
                for i in range(len(panel_rows) if panel is not None else 1):
                    steps=[]
                    z=panel_rows[i:i+1].cuda() if panel is not None else x
                    if witness and panel is not None:print('harpq_panel_case',p,i,file=sys.stderr,flush=True)
                    values=forward(block,rotary,cfg,z,[3,1] if packed else [4],check if packed else None,p if witness else None)
                    if protected:require(block.block_sparse_moe.decisions==i+1,'guard must skip prefill and see one decode per case')
                    require(all(np.isfinite(v).all() for v in values.values()),'nonfinite block result')
                    stem=f'c{i:02d}-p{p}' if panel is not None else f'p{p}'
                    hashes={}
                    for k,v in values.items():
                        path=a.out/f'{stem}-{k}.npy';np.save(path,v,allow_pickle=False);hashes[k]=sha256_file(path)
                    samples.append(dict(hashes=hashes,steps=steps))
                    if panel is not None:print(a.mode,p,'case',i,flush=True)
                data[p]=samples if panel is not None else samples[0]
            del block
            print(a.mode,'prefix',p,flush=True)
    report=dict(mode=a.mode,kind=a.kind,receipt=a.receipt_sha,device=torch.cuda.get_device_name(),
        torch=torch.__version__,library=sha256_file(a.library),data=data,opening=opening,demand_set=pin)
    if panel is not None:report.update(panel_sha=panel_pin,panel_prefix=prefix)
    if protected:report.update(protect_current=True,route_id_control_d2h=(len(panel_rows) if panel is not None else 4)*2*8)
    dump(a.out/'report.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('stream','all-experts','oracle','original'))
    parser.add_argument('--io-witness',action='store_true',help='mark forward ranges in direct SQE stderr and record Linux block reads')
    parser.add_argument('--protect-current',action='store_true',help='reserve existing single-token top-2 sessions; leave prefill unchanged')
    parser.add_argument('--opening',choices=('stage','extent','demand','demand-stage'),default='stage')
    parser.add_argument('--demand-set-sha256',help='externally trusted nine-group index pin for demand opening')
    parser.add_argument('--kind',choices=('fixture','pretrained'),required=True)
    parser.add_argument('--receipt-sha',required=True)
    parser.add_argument('--panel',type=Path,help='sealed offline four-position input panel')
    parser.add_argument('--panel-ids',type=Path)
    parser.add_argument('--panel-sha')
    parser.add_argument('--panel-prefix',type=int,choices=range(5))
    for k in ('library','out','package','metadata','shard'):parser.add_argument('--'+k,type=Path,required=k in ('library','out','package'))
    run(parser.parse_args())
