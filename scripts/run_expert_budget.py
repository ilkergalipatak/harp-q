"""Two equal-traffic dispatch policies on a checkpoint-named Mixtral block. No network."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer,MixtralRotaryEmbedding
from check_routed_experts import CountedSession
from harpq.checkpoint_block import ATTN,BASE,SHARED,checkpoint_calls,expert_names
from harpq.chunk_codec import ChunkLayout,plan_chunks
from harpq.expert_read_budget import expert_stage_bytes,plan_experts
from harpq.expert_budget_evidence import exhaustive,stage_slots
from harpq.integrity import sha256_file
from harpq.lazy_experts import LazyExperts,bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.moe_demand import group_options
from harpq.streamed_expert import RoutedPacketLinear
from harpq.streamed_tinyllama import PacketLinear
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from prepare_mixtral_block import dump,require
from run_mixtral_block import setup,set_weight,dense_package,forward


def run(a):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong GPU')
    streamed=a.mode=='stream'
    r,cfg,layout,shared,catalog=setup(a);root=a.package
    cost=expert_stage_bytes(cfg.hidden_size,cfg.intermediate_size)
    opts=group_options(root,a.receipt_sha,'demand',a.pin)
    crc=native_checksum(a.library)
    def session(path):
        if path!=root/'attention':
            e=int(path.name.removeprefix('expert-'));names=expert_names(e)
            doc=json.loads(bound_bytes(path/'manifest.json',catalog[e]['manifest_sha256'],65536))
            shapes={m['id']:ChunkLayout(m['original_shape'],m['group_size'],m['total_stage_count'],
                                       m['chunk_tile_columns']) for m in doc['matrices']}
            require(shapes=={n:plan_chunks(layout[n]) for n in names},'actual expert differs from admitted geometry')
        return ProjectionSession(a.library,path,0,0,**opts(path))
    a.out.mkdir(mode=0o700);results={}
    with torch.inference_mode():
        x=shared['input_rows'].cuda()[None];rotary=MixtralRotaryEmbedding(cfg,device='cuda')
        for env in ('tight','roomy'):
            for lane in ('round-robin','gate'):
                key=f'{env}-{lane}';steps=[]
                with ExitStack() as stack:
                    with torch.device('meta'):block=MixtralDecoderLayer(cfg,layer_idx=0)
                    for n in SHARED:set_weight(block,n,shared[n+'.weight'],layout)
                    if streamed:
                        att=CountedSession(stack.enter_context(session(root/'attention')))
                        lazy=stack.enter_context(LazyExperts(root/'experts',r['catalog'],torch.cuda.current_device(),session))
                        moe=CountedSession(lazy);moe.calls=att.calls;moe.block_deltas=att.block_deltas
                        def state(s,p):return SimpleNamespace(session=s,prefix=p,prefill=True,
                            names=[],counts=Counter(),memory=Counter())
                        owners=[state(moe,0) for _ in range(8)];attention=state(att,2)
                        def replace(n,op):
                            parent,leaf=n.removeprefix(BASE).rsplit('.',1);setattr(block.get_submodule(parent),leaf,op)
                        for n in ATTN:replace(n,PacketLinear(n,*layout[n],attention))
                        for e,o in enumerate(owners):
                            for n in expert_names(e):replace(n,RoutedPacketLinear(n,*layout[n],o))
                        require(not any(lazy.opens) and set(dict(block.named_parameters()))==
                                {n.removeprefix(BASE)+'.weight' for n in SHARED},'eager weight on native path')
                    else:
                        dense_package(block,root/'attention',ATTN,2,layout,crc)
                        for e in range(8):
                            sub=root/'experts'/f'expert-{e}'
                            bound_bytes(sub/'manifest.json',catalog[e]['manifest_sha256'],65536)
                            dense_package(block,sub,expert_names(e),1,layout,crc)
                    def route(_gate,_args,logits):
                        # Observe the same gate output, without changing HF dispatch or copying activations/KV.
                        scores,idx=logits.softmax(-1,dtype=torch.float32).topk(2,dim=-1)
                        ids=idx.tolist();ws=(scores/scores.sum(-1,keepdim=True)).tolist()
                        slots=stage_slots(len(ids),env);limit=slots*cost
                        if streamed:
                            chosen=plan_experts(ids,ws,cost,limit,lane)
                            for e,o in enumerate(owners):o.prefix=chosen.get(e,0)
                        else:
                            chosen=exhaustive(ids,ws,slots,lane)
                            for e,p in chosen.items():
                                dense_package(block,root/'experts'/f'expert-{e}',expert_names(e),p,layout,crc)
                        steps.append(dict(routes=ids,weights=ws,prefix=chosen,cap=limit))
                    stack.callback(block.block_sparse_moe.gate.register_forward_hook(route).remove)
                    def finish(ids,delta):
                        step=steps[-1];require(step['routes']==ids,'gate and actual HF dispatch differ')
                        if streamed:
                            require([(v['name'],v['rows']) for v in att.calls]==checkpoint_calls(ids),'wrong dispatch')
                            step.update(calls=att.calls.copy(),opens=lazy.opens.copy(),block_bytes=delta,
                                        per_call_block=att.block_deltas.copy())
                            att.calls.clear();att.block_deltas.clear()
                    block.eval()
                    values=forward(block,rotary,cfg,x,[3,1],finish,2 if streamed else None)
                    hashes={}
                    for name,v in values.items():
                        require(np.isfinite(v).all(),'nonfinite result')
                        path=a.out/f'{key}-{name}.npy';np.save(path,v,allow_pickle=False);hashes[name]=sha256_file(path)
                    require(len(steps)==2,'missing gate call')
                    results[key]=dict(steps=steps,hashes=hashes)
                del block
    dump(a.out/'report.json',dict(kind=a.kind,mode=a.mode,receipt=a.receipt_sha,pin=a.pin,cost=cost,
         library=sha256_file(a.library),device=torch.cuda.get_device_name(),torch=torch.__version__,results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('stream','oracle'))
    p.add_argument('--kind',required=True,choices=('fixture','pretrained'))
    for k in ('library','package','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('receipt-sha','pin'):p.add_argument('--'+k,required=True)
    run(p.parse_args())
