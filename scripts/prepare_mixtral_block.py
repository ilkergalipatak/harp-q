"""Offline first-shard exporter. The explicitly labeled reduced fixture cannot pass the pretrained gate."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from harpq.checkpoint_block import ATTN,SHARED,TOKEN_IDS,block_layout,expert_names,export_sizes
from harpq.chunk_container import write_chunked_container
from harpq.integrity import sha256_file
from harpq.mistral_packing import quantize_aligned,native_checksum
from harpq.mixtral_plan import CONFIG_SHA,INDEX_SHA,FIRST,FIRST_SIZE,FIRST_SHA,block_shards,REVISION
from harpq.quantization import quantize_progressive


def require(ok,msg):
    if not ok:raise ValueError(msg)


def dump(path,value):
    with path.open('x') as f:json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False)


def geometry(cfg):
    require(cfg['model_type']=='mixtral' and (cfg['num_local_experts'],cfg['num_experts_per_tok'])==(8,2),
            'expected eight-expert top-2 Mixtral config')
    return block_layout(*(cfg[k] for k in ('hidden_size','intermediate_size','num_attention_heads','num_key_value_heads')))


def fixture(out):
    out.mkdir(mode=0o700)
    cfg=dict(model_type='mixtral',hidden_size=256,intermediate_size=512,num_attention_heads=4,num_key_value_heads=2,
             num_local_experts=8,num_experts_per_tok=2,num_hidden_layers=1,vocab_size=8192,rms_norm_eps=1e-5,
             rope_theta=1000000.,hidden_act='silu',attention_dropout=0.,router_jitter_noise=0.,max_position_embeddings=64)
    dump(out/'config.json',cfg)
    rng=torch.Generator().manual_seed(49201)
    def noise(shape):return torch.randn(shape,generator=rng)
    weights={}
    for n,shape in sorted(geometry(cfg).items()):
        w=(1+.03*noise(shape)) if len(shape)==1 else (.35*noise(shape)/(shape[1]**.5))
        weights[n+'.weight']=w.to(torch.bfloat16)
    weights['model.embed_tokens.weight']=(.1*noise((8192,256))).to(torch.bfloat16)
    dump(out/'index.json',dict(weight_map={k:FIRST for k in weights}))
    save_file(weights,str(out/FIRST))


def source_info(kind,meta,shard):
    cfg=json.loads((meta/'config.json').read_bytes())
    source=sha256_file(shard) if kind=='fixture' or (shard.name==FIRST and shard.stat().st_size==FIRST_SIZE) else None
    if kind=='pretrained':
        require(source==FIRST_SHA and sha256_file(meta/'config.json')==CONFIG_SHA and
                sha256_file(meta/'index.json')==INDEX_SHA,'wrong pretrained shard, config or index')
    else:
        require(kind=='fixture' and cfg['hidden_size']==256 and cfg['num_hidden_layers']==1 and
                source not in (None,FIRST_SHA),'not reduced fixture')
    names=json.loads((meta/'index.json').read_bytes())['weight_map']
    require(block_shards(names,0)==[FIRST] and names['model.embed_tokens.weight']==FIRST,'inputs not all in first shard')
    return cfg,{k for k,v in names.items() if v==FIRST},source


def prepare(kind,meta,shard,library,out):
    cfg,keys,digest=source_info(kind,meta,shard)
    layout=geometry(cfg);crc=native_checksum(library)
    forecast=export_sizes(layout)
    if kind=='pretrained':
        # Nine v2 containers each bound their index to 64 MiB and manifest to 16 MiB.
        allowance=forecast['aligned_pack_bytes']+forecast['shared_fp32_bytes']+9*(80<<20)+(256<<20)
        require(FIRST_SIZE+allowance<=16<<30 and shutil.disk_usage(out.parent).free>=allowance,
                'first-shard experiment exceeds disk envelope')
    out.mkdir(mode=0o700);(out/'experts').mkdir()
    (out/'config.json').write_bytes((meta/'config.json').read_bytes())
    experts=[];shared={};checked=0;size=count=0
    with safe_open(shard,framework='pt',device='cpu') as f:
        require(set(f.keys())==keys,'first-shard key set differs from pinned index')
        def weight(n):
            w=f.get_tensor(n+'.weight')
            require(tuple(w.shape)==layout[n] and w.dtype in (torch.float16,torch.bfloat16),f'bad shape or dtype: {n}')
            return w
        for n in SHARED:shared[n+'.weight']=weight(n).float()
        emb=f.get_slice('model.embed_tokens.weight')
        require(tuple(emb.get_shape())==(cfg['vocab_size'],cfg['hidden_size']),'embedding table geometry')
        shared['input_rows']=torch.cat([emb[i:i+1].float() for i in TOKEN_IDS])
        require(all(w.isfinite().all().item() for w in shared.values()),'nonfinite inputs')
        save_file(shared,str(out/'shared.safetensors'))
        for group,names in [('attention',ATTN),*((f'experts/expert-{i}',expert_names(i)) for i in range(8))]:
            mats={}
            for n in names:
                w=weight(n);q=quantize_aligned(w);tile=quantize_progressive(w[:128,:128].float().numpy())
                for a,b in zip(q.stages,tile.stages,strict=True):
                    np.testing.assert_array_equal(a.packed_codes.reshape(w.shape[0],-1)[:128,:32].ravel(),b.packed_codes)
                    np.testing.assert_array_equal(a.scales[:1,:1].view('u2'),b.scales.view('u2'))
                mats[n]=q;checked+=1
            manifest=write_chunked_container(out/group,mats,checksum=crc)
            size+=sum(v['size'] for v in manifest['packs']);count+=manifest['packet_count']
            h=sha256_file(out/group/'manifest.json')
            if group=='attention':attention=h
            else:experts.append(dict(matrices=list(names),manifest_sha256=h))
            del mats,w,q
            print('packed',group,flush=True)
    require((size,count,sum(t.nbytes for t in shared.values()))==(forecast['aligned_pack_bytes'],
            forecast['packets'],forecast['shared_fp32_bytes']),'export differs from size forecast')
    dump(out/'experts/expert-set.json',dict(version=1,experts=experts))
    dump(out/'receipt.json',dict(kind=kind,revision=REVISION if kind=='pretrained' else None,
        shard_sha256=digest,config_sha256=sha256_file(out/'config.json'),attention=attention,
        catalog=sha256_file(out/'experts/expert-set.json'),shared=sha256_file(out/'shared.safetensors'),
        tile_checks=checked,input_ids=list(TOKEN_IDS)))
    print('receipt',sha256_file(out/'receipt.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('make-fixture','fixture','pretrained'))
    for k in ('metadata','shard','library','out'):p.add_argument('--'+k,type=Path,required=k=='out')
    a=p.parse_args()
    if a.mode=='make-fixture':fixture(a.out)
    else:prepare(a.mode,a.metadata,a.shard,a.library,a.out)
