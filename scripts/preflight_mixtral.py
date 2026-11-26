"""Validate locally saved official JSON only; no network, tensor payload or CUDA allocation."""
import argparse
import json
from pathlib import Path
import re
import torch
import transformers
from transformers import MixtralConfig,MixtralForCausalLM
from harpq.integrity import sha256_file
from harpq.checkpoint_block import block_layout,export_sizes,route_geometry
from harpq.mixtral_plan import REVISION,INDEX_SHA,CONFIG_SHA,FIRST,FIRST_SIZE,FIRST_SHA,block_shards,block_tensors


def inspect(root):
    if sha256_file(root/'index.json')!=INDEX_SHA or sha256_file(root/'config.json')!=CONFIG_SHA:
        raise ValueError('wrong index or config')
    read=lambda p:json.loads((root/p).read_bytes())
    idx=read('index.json');weights=idx['weight_map'];api=read('inventory.json')
    if api['sha']!=REVISION or api['id']!='mistralai/Mixtral-8x7B-v0.1':raise ValueError('wrong revision')
    cfg=MixtralConfig.from_pretrained(root,local_files_only=True)
    if (cfg.num_hidden_layers,cfg.num_local_experts,cfg.num_experts_per_tok)!=(32,8,2):raise ValueError('wrong topology')
    with torch.device('meta'):net=MixtralForCausalLM(cfg)
    params=dict(net.named_parameters())
    if len(params)!=995 or set(weights)!=set(params) or not all(v.is_meta for v in params.values()):
        raise ValueError('architecture differs from checkpoint')
    layout=block_layout(cfg.hidden_size,cfg.intermediate_size,cfg.num_attention_heads,cfg.num_key_value_heads)
    if ({n+'.weight' for n in layout}!=block_tensors(0) or
            any(tuple(params[n+'.weight'].shape)!=shape for n,shape in layout.items()) or
            weights['model.embed_tokens.weight']!=FIRST):
        raise ValueError('block exporter geometry or embedding source disagrees with checkpoint')
    sources={v['rfilename']:v for v in api['siblings']};shards={}
    if set(weights.values())!={f'model-{i:05}-of-00019.safetensors' for i in range(1,20)}:
        raise ValueError('unexpected shard names')
    for name in sorted(set(weights.values())):
        row=sources[name];lfs=row['lfs']
        if row['size']!=lfs['size'] or not re.fullmatch('[0-9a-f]{64}',lfs['sha256']):raise ValueError('bad LFS metadata')
        shards[name]=dict(bytes=row['size'],sha256=lfs['sha256'])
    total=sum(v['bytes'] for v in shards.values());n=sum(v.numel() for v in params.values())
    if (2*n!=idx['metadata']['total_size'] or total!=93405713504 or total>95_000_000_000
            or block_shards(weights,0)!=[FIRST] or shards[FIRST]!=dict(bytes=FIRST_SIZE,sha256=FIRST_SHA)):
        raise ValueError('budget, payload shape or first-shard identity changed')
    return dict(revision=REVISION,config_sha256=CONFIG_SHA,index_sha256=INDEX_SHA,transformers=transformers.__version__,
                storage_assumption='two bytes per checkpoint element, verified against index payload total',
                parameters=n,weight_names=len(params),all_meta=True,shards=shards,all_file_bytes=total,
                block0_prepared_payload=export_sizes(layout),block0_route_geometry=route_geometry(layout),
                first_shard=FIRST,block0_payload_bytes=2*sum(params[k].numel() for k in block_tensors(0)),
                expert_payload_bytes=2*sum(params[k].numel() for k in block_tensors(0) if '.experts.0.' in k))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=inspect(a.directory)
    with a.output.open('x') as f:json.dump(r,f,sort_keys=True)
    print(r['weight_names'],'meta tensors; first file bytes',r['shards'][FIRST]['bytes'],'total',r['all_file_bytes'])
