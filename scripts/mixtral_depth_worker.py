"""One isolated arm of the three-block fidelity study; online arms accept no shard path."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer,MixtralRotaryEmbedding
from harpq.checkpoint_block import BASE,ATTN,SHARED,checkpoint_calls,expert_names
from harpq.integrity import sha256_file
from harpq import mixtral_horizon as horizon, mixtral_wsl as wsl
from harpq.mixtral_depth import layer_keys,SECOND_SHA
from harpq.mixtral_phase import depths,read_panel
from harpq.mixtral_plan import CONFIG_SHA,FIRST,FIRST_SHA,INDEX_SHA,REVISION
from harpq.mixtral_vo import stage
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from mistral_mixed_inputs import device_settings
from mixtral_panel_inputs import RECEIPT,TABLE
from mixtral_vo_worker import bind,dense_attention
from prepare_mixtral_block import dump,geometry,require
from prepare_mixtral_depth import sources
from run_mixtral_block import dense_package,forward,set_weight


def digest(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


@torch.inference_mode()
def run(a):
    mode,p=a.mode,a.arm
    bf=mode=='bf16';trace=mode=='trace'
    require((p==0)==bf and ((a.first is not None and a.second is not None) if bf
            else a.first is None and a.second is None),'invalid arm or raw weight access')
    require(sha256_file(a.lib)==wsl.TRACE_SHA and sha256_file(a.meta/'config.json')==CONFIG_SHA and
            sha256_file(a.meta/'index.json')==INDEX_SHA,'wrong program inputs')
    samples=wsl.check_idle(a.gpu);wsl.verify_cuda_mask(a.gpu);device_settings()
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090' and
            torch.__version__=='2.7.1+cu126','wrong runtime')
    ids=read_panel(a.panel,long_decode=True)
    cfgdict=json.loads((a.meta/'config.json').read_bytes())
    cfg=MixtralConfig.from_dict(cfgdict);cfg._attn_implementation='eager'
    index=json.loads((a.meta/'index.json').read_bytes())['weight_map']
    layout=geometry(cfgdict);rotary=MixtralRotaryEmbedding(cfg,device='cuda')
    pins=json.loads(bound_bytes(a.packs/'pins.json',a.pin_sha,65536))
    require(len(pins)==3 and pins[0]==dict(receipt=RECEIPT,table=TABLE),'wrong block-zero identity')
    a.out.mkdir();reports=[]
    with ExitStack() as stack:
        blocks=[];states=[]
        if bf:
            _,files=sources(a.meta,a.first,a.second,stack)
            emb=files[FIRST].get_slice('model.embed_tokens.weight')
            require(emb.get_dtype()=='BF16' and emb.get_shape()==[32000,4096],'embedding geometry')
            rows=torch.cat([emb[k:k+1].float() for k in ids.ravel().tolist()]).reshape(*ids.shape,-1)
            a.inputs.mkdir();np.save(a.inputs/'rows.npy',rows.numpy(),allow_pickle=False)
            dump(a.inputs/'meta.json',dict(ids=ids.tolist(),shard=FIRST_SHA,rows=sha256_file(a.inputs/'rows.npy')))
        else:
            require(json.loads((a.inputs/'meta.json').read_bytes())==dict(ids=ids.tolist(),shard=FIRST_SHA,
                    rows=sha256_file(a.inputs/'rows.npy')),'wrong panel embeddings')
            rows=torch.from_numpy(np.load(a.inputs/'rows.npy',allow_pickle=False))
        require(rows.shape==(9,62,4096) and rows.dtype==torch.float32 and rows.isfinite().all(),'bad embeddings')
        rows=rows.cuda().to(torch.bfloat16 if bf else torch.float32)
        for i,pin in enumerate(pins):
            package=a.base_package if i==0 else a.packs/str(i)
            keys=layer_keys(index,i)
            receipt=json.loads(bound_bytes(package/'receipt.json',pin['receipt'],65536))
            if i:require(receipt['layer']==i and receipt['source_keys']==keys and receipt['revision']==REVISION
                         and receipt['shards']==[FIRST_SHA,SECOND_SHA] and receipt['index']==INDEX_SHA,'wrong block source')
            require(sha256_file(package/'shared.safetensors')==receipt['shared'],'wrong shared weights')
            shared=load_file(package/'shared.safetensors')
            # Each forward has its own DynamicCache, hence uses local cache slot 0 even for physical layers 1/2.
            with torch.device('meta'):block=MixtralDecoderLayer(cfg,layer_idx=0)
            if bf:
                for n in layout:
                    key=keys[n+'.weight'];w=files[index[key]].get_tensor(key)
                    require(w.dtype==torch.bfloat16 and tuple(w.shape)==layout[n],'wrong BF16 source')
                    if n in SHARED:require(torch.equal(w.float(),shared[n+'.weight']),'shared source mismatch')
                    block.get_submodule(n.removeprefix(BASE)).weight=torch.nn.Parameter(w.cuda(),requires_grad=False)
            else:
                for n in SHARED:set_weight(block,n,shared[n+'.weight'],layout)
                if trace:
                    args=SimpleNamespace(package=package,library=a.lib)
                    states.append(bind(block,layout,receipt,args,stack,p//10,receipt_pin=pin['receipt'],table_pin=pin['table']))
                else:
                    crc=native_checksum(a.lib)
                    dense_attention(block,package/'attention',layout,crc,p//10,p%10,62)
                    for e in range(8):dense_package(block,package/'experts'/f'expert-{e}',expert_names(e),2,layout,crc)
            blocks.append(block.eval())
        for j,start in enumerate(rows.split(1)):
            z=start
            for i,block in enumerate(blocks):
                # Hash diagnostic copies; z itself stays on the GPU and is the arm's own previous output.
                input_hash=digest(z[0].float().cpu().numpy())
                if trace:
                    sa,se=states[i]
                    print('depth_layer',j,i,file=sys.stderr,flush=True)
                    print('harpq_vo_case',p,j,file=sys.stderr,flush=True)
                def switch(pos):
                    sa.matrix_prefixes={n:stage(n,depths(p,pos,62)) for n in ATTN}
                def check(routes,_):
                    require(sa.names+se.names==[n for n,_ in checkpoint_calls(routes)],'wrong projection routing')
                    for owner in (sa,se):
                        require(not any(owner.counts[k] for k in ('fallback_projections','discarded_chunks',
                                 'ram_hits','gpu_hits')),'unexpected fallback or cache hit')
                        owner.names.clear();owner.counts.clear()
                vals,z=forward(block,rotary,cfg,z,[62] if mode=='dense' else horizon.GROUPS,
                    check if trace else None,p if trace else None,before_group=switch if trace else None,
                    return_device_hidden=True)
                require(z.is_cuda and all(np.isfinite(v).all() for v in vals.values()),'bad layer output')
                np.savez(a.out/f'{j}-{i}.npz',**vals)
                reports.append(dict(case=j,layer=i,input=input_hash,hashes={k:digest(v) for k,v in vals.items()}))
            print('completed case',j,flush=True)
    dump(a.out/'report.json',dict(mode=mode,arm=p,pins=a.pin_sha,gpu=a.gpu,admission=samples,data=reports))


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('mode',choices=('bf16','trace','dense'));q.add_argument('arm',type=int,choices=(0,32,33))
    for k in ('meta','first','second','lib','inputs','panel','packs','base-package','out'):
        q.add_argument('--'+k,type=Path,required=k not in ('first','second'))
    q.add_argument('--pin-sha',required=True);q.add_argument('--gpu',required=True);a=q.parse_args()
    with wsl.gpu_lock(a.gpu):run(a)
