"""CPU-only replay: authenticate receipts, verify per-call traffic and independently compare each block output."""
import argparse
import json
from pathlib import Path
import numpy as np

from harpq.checkpoint_block import ATTN,MOE,TOKEN_IDS,block_layout,checkpoint_calls,compare_block,expert_names
from harpq.chunk_codec import ChunkLayout
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_plan import CONFIG_SHA,FIRST_SHA,REVISION
from check_routed_experts import nominal,require


def audit(a):
    d=a.package;r=json.loads(bound_bytes(d/'receipt.json',a.receipt_sha,65536))
    cfg=json.loads(bound_bytes(d/'config.json',r['config_sha256'],65536))
    h,f,n,k=[cfg[t] for t in ('hidden_size','intermediate_size','num_attention_heads','num_key_value_heads')]
    geometry=block_layout(h,f,n,k)
    require(r['kind']==a.kind and r['tile_checks']==28 and r['input_ids']==list(TOKEN_IDS)
            and sha256_file(d/'shared.safetensors')==r['shared'],'wrong receipt or shared data')
    require((r['shard_sha256'],r['config_sha256'],r['revision'])==(FIRST_SHA,CONFIG_SHA,REVISION)
            if a.kind=='pretrained' else h==256 and r['shard_sha256']!=FIRST_SHA and r['revision'] is None,'wrong source kind')
    group=json.loads(bound_bytes(d/'experts/expert-set.json',r['catalog'],65536))['experts']
    layouts={}
    for path,expected,ids in [(d/'attention',r['attention'],ATTN),*[(d/'experts'/f'expert-{e}',
            v['manifest_sha256'],expert_names(e)) for e,v in enumerate(group)]]:
        cat=json.loads(bound_bytes(path/'manifest.json',expected,65536))['matrices']
        require({v['id']:tuple(v['original_shape']) for v in cat}=={key:geometry[key] for key in ids},'geometry mismatch')
        layouts.update({v['id']:ChunkLayout(v['original_shape'],v['group_size'],v['total_stage_count'],
                                               v['chunk_tile_columns']) for v in cat})
    require(len(group)==8 and len(layouts)==28,'missing projection')
    lib=sha256_file(a.library);modes={}
    for mode in ('stream','oracle','original'):
        folder=getattr(a,mode);run=json.loads((folder/'report.json').read_bytes())
        require((run['receipt'],run['mode'],run['kind'],run['library'],run['device'])==
                (a.receipt_sha,mode,a.kind,lib,'NVIDIA GeForce RTX 4090'),'wrong run identity')
        data=run['data']
        require(set(data)==({'0'} if mode=='original' else set('1234')),'wrong prefix coverage')
        modes[mode]={}
        for key,row in data.items():
            val={}
            for item in ('hidden','value','key','router','top2'):
                file=folder/f'p{key}-{item}.npy';require(sha256_file(file)==row['hashes'][item],'array checksum')
                val[item]=np.load(file,allow_pickle=False)
            modes[mode][int(key)]=(val,row['steps'])
    result={}
    for p in range(1,5):
        y,steps=modes['stream'][p];dense=modes['oracle'][p][0];src=modes['original'][0][0]
        stats=compare_block(y,dense,src,h,n,k);lru=[];opens=[0]*8;ios=[]
        require(len(steps)==2,'missing prefill/decode')
        for s,route in zip(steps,[y['top2'][:3].tolist(),y['top2'][3:].tolist()],strict=True):
            calls=[]
            for name,size in checkpoint_calls(route):
                calls.append(dict(name=name,rows=size,**nominal(layouts[name],p)))
                if name.startswith(MOE):
                    e=int(name.removeprefix(MOE).split('.')[1])
                    if e not in lru:
                        if len(lru)==2:lru.pop(0)
                        opens[e]+=1
                    else:lru.remove(e)
                    lru.append(e)
            require(s['routes']==route and s['calls']==calls and s['opens']==opens,'wrong actual expert, open or packet traffic')
            ios.append(dict(routes=route,projections=len(calls),ssd=sum(c['ssd_physical'] for c in calls),
                            h2d=sum(c['weight_h2d'] for c in calls)))
        result[p]=dict(**stats,steps=ios,opens=opens)
    return dict(kind=a.kind,passed=True,receipt=a.receipt_sha,source_sha256=r['shard_sha256'],prefixes=result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind',choices=('fixture','pretrained'),required=True);parser.add_argument('--receipt-sha',required=True)
    for arg in ('package','library','stream','oracle','original','output'):parser.add_argument('--'+arg,required=True,type=Path)
    a=parser.parse_args();result=audit(a)
    with a.output.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print(a.kind,'all prefixes, routed calls and KV validated')
