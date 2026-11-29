"""Paired one-token E6-output interventions on a pre-sealed, fresh Mixtral decode panel."""
import argparse
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache, MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRotaryEmbedding

from harpq import mixtral_wsl as wsl
from harpq.checkpoint_block import ATTN, BASE, SHARED, checkpoint_calls
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_depth import new_panel, layer_keys
from harpq.mixtral_e6_holdout import WINDOWS, PREFILL, LENGTH, summary
from harpq.mixtral_plan import FIRST
from harpq.mixtral_vo import stage
from mistral_mixed_inputs import device_settings
from mixtral_token29 import GPU, PINS, POS
from mixtral_token29_block0 import empty, packet_block
from prepare_mixtral_block import dump, geometry, require
from prepare_mixtral_depth import sources

SEAL = '88de50f757e301fc029001e7eeceacb193eea58a2bee87f2a456236ce7a8132a'
ANCHOR = 'ed326e5128f8ddc24247e0cbca70af4cffefc2647eee17eb37ed402b87a39209'
STEPS = [(0,PREFILL)] + [(p,1) for p in range(PREFILL,LENGTH)]


def attend(b, rotary, x, past, pos):
    n = x.shape[1]
    require(past.get_seq_length()==pos, 'wrong prefix')
    t = torch.arange(pos,pos+n,device=x.device)
    mask = x.new_zeros(n,pos+n).masked_fill_(torch.arange(pos+n,device=x.device)[None,:]>t[:,None],
                                             torch.finfo(x.dtype).min)[None,None]
    a, _ = b.self_attn(hidden_states=b.input_layernorm(x), position_embeddings=rotary(x,t[None]),
                       attention_mask=mask, position_ids=t[None], past_key_value=past,
                       use_cache=True, cache_position=t)
    require(past.get_seq_length()==pos+n, 'missing KV append')
    return x+a


def gate1(block, gate, rotary, x, cache, pos):
    r = attend(block,rotary,x,cache,pos)
    z = block.post_attention_layernorm(r)
    logits = gate(z.reshape(-1,z.shape[-1]))
    require(logits.isfinite().all(), 'nonfinite gate')
    return logits.float().softmax(-1).topk(2).indices.tolist(), logits


def ref_window(blocks, rotary, embed):
    b0,b1=blocks; c0,c1=DynamicCache(),DynamicCache()
    teacher={}
    raw6=[]
    def observe(_m,_args,y):
        if y.numel(): raw6.append(y)
    with ExitStack() as hooks:
        hooks.callback(b0.block_sparse_moe.experts[6].register_forward_hook(observe).remove)
        for pos,n in STEPS:
            x=embed[:,pos:pos+n].contiguous()
            z=attend(b0,rotary,x,c0,pos)
            h=b0.post_attention_layernorm(z)
            raw6.clear()
            m,l0=b0.block_sparse_moe(h)
            ids0=l0.float().softmax(-1).topk(2).indices.tolist()
            ids1,l1=gate1(b1,b1.block_sparse_moe.gate,rotary,z+m,c1,pos)
            if pos:
                if 6 in ids0[0]:
                    require(len(raw6)==1,'missing natural BF16 E6')
                    e6=raw6[0].float()
                else:
                    # Oracle only; never introduce a third expert on the packet path.
                    e6=b0.block_sparse_moe.experts[6](h.reshape(1,-1)).float()
                require(e6.shape==(1,4096) and e6.isfinite().all(),'invalid teacher E6')
                teacher[pos]=(ids0[0],ids1[0],e6)
    return teacher


def fork_history(cache, pos):
    require(cache.get_seq_length()==pos,'fork at wrong position')
    alt=DynamicCache()
    alt.update(cache.key_cache[0].clone(),cache.value_cache[0].clone(),0)
    return alt


def packet_window(owners, rotary, embed, teacher, arm, j, token_ids, anchor):
    (b0,a0,e0),(b1,a1,e1)=owners
    c0,c1=DynamicCache(),DynamicCache()
    gate=b1.block_sparse_moe.moe.gate
    records=[]; raw={}
    def hook(i):
        def capture(_m,_args,y):
            if y.shape[0]: raw[i]=y
        return capture
    with ExitStack() as hooks:
        for i,module in enumerate(b0.block_sparse_moe.moe.experts):
            hooks.callback(module.register_forward_hook(hook(i)).remove)
        for pos,n in STEPS:
            for sa in (a0,a1):
                sa.matrix_prefixes={k:stage(k,3 if pos==0 else int(arm[-1])) for k in ATTN}
            x=embed[:,pos:pos+n].contiguous()
            z=attend(b0,rotary,x,c0,pos)
            raw.clear()
            m,logits=b0.block_sparse_moe(b0.post_attention_layernorm(z))
            w,ids=logits.float().softmax(-1).topk(2,dim=-1)
            w=w/w.sum(-1,keepdim=True)
            routes=ids.tolist()
            require(a0.names+e0.names==[k for k,_ in checkpoint_calls(routes)],'nonselected projection')
            a0.names.clear(); e0.names.clear()
            alt=None
            if pos:
                pair=routes[0]; ranks={i:k for k,i in enumerate(pair)}
                require(set(raw)==set(pair),'wrong raw expert IDs')
                lo,hi=sorted(pair)
                def mixture(values):
                    return values[lo]*w[0,ranks[lo]] + values[hi]*w[0,ranks[hi]]
                require(torch.equal(m.reshape(1,-1),mixture(raw)),'unweighted expert reconstruction')
                bf0,bf1,bf6=teacher[pos]
                if 6 in pair:
                    alt=fork_history(c1,pos)
                    yfix=z+mixture({**raw,6:bf6})
            q1,base=gate1(b1,gate,rotary,z+m,c1,pos)
            if pos:
                if alt is None:
                    patched,mod=q1,base
                else:
                    patched,mod=gate1(b1,gate,rotary,yfix,alt,pos)
                    for k in ('key_cache','value_cache'):
                        require(torch.equal(getattr(c1,k)[0][:,:,:pos],getattr(alt,k)[0][:,:,:pos]),
                                'patched historical KV')
                records.append(dict(window=j,pos=pos,token=int(token_ids[pos]),bf0=bf0,bf1=bf1,q0=pair,
                                    q1=q1[0],patched=patched[0]))
                if j==-1 and pos==POS:
                    require(bf1==[2,0] and pair==bf0==[6,2],'wrong discovery control')
                    for tag,val in [('000',base),('100',mod)]:
                        require(val.flatten().tolist()==anchor['arms'][arm]['cells'][tag]['logits'],
                                'discovery logits do not match original GPU path')
            require(a1.names==list(ATTN)*(1+int(alt is not None)) and not e1.names and
                    not any(e1.session.opens),'unexpected block-1 projection')
            a1.names.clear()
    return records


@torch.inference_mode()
def run(a):
    wsl.check_idle(GPU); wsl.verify_cuda_mask(GPU); device_settings()
    require(torch.cuda.device_count()==1 and torch.__version__=='2.7.1+cu126' and
            sha256_file(a.lib)==wsl.TRACE_SHA,'runtime identity')
    seal=json.loads(bound_bytes(a.panel/'seal.json',SEAL,65536))
    ids=np.load(BytesIO(bound_bytes(a.panel/'ids.npy',seal['ids'],1<<20)),allow_pickle=False)
    require(ids.shape==(WINDOWS,LENGTH) and ids.dtype==np.int64,'wrong panel')
    ids=np.vstack((new_panel(a.depth_panel)[1,:LENGTH],ids))
    anchor=json.loads(bound_bytes(a.anchor/'result.json',ANCHOR,65536))
    pins=json.loads(bound_bytes(a.packs/'pins.json',PINS,65536))
    a.out.mkdir(mode=0o700)
    with ExitStack() as stack:
        index,files=sources(a.meta,a.first,a.second,stack)
        cd=json.loads((a.meta/'config.json').read_bytes())
        cfg=MixtralConfig.from_dict(cd); cfg._attn_implementation='eager'
        layout=geometry(cd); rotary=MixtralRotaryEmbedding(cfg,device='cuda')
        emb=files[FIRST].get_slice('model.embed_tokens.weight')
        values=torch.stack([torch.cat([emb[int(i):int(i)+1] for i in row]) for row in ids]).cuda()
        require(values.shape==(WINDOWS+1,LENGTH,4096) and values.dtype==torch.bfloat16,'embeddings')
        refs=[]
        for i,names in [(0,layout),(1,(*SHARED,*ATTN))]:
            b=empty(cfg); keys=layer_keys(index,i)
            for name in names:
                k=keys[name+'.weight']; w=files[index[k]].get_tensor(k)
                require(w.dtype==torch.bfloat16 and tuple(w.shape)==layout[name],'bad source tensor')
                b.get_submodule(name.removeprefix(BASE)).weight=torch.nn.Parameter(w.cuda(),False)
            refs.append(b)
        teacher=[ref_window(refs,rotary,values[k:k+1]) for k in range(len(ids))]
    print('bf16_complete',flush=True)
    results={}
    for arm in ('trace33','trace32'):
        rows=[]
        with ExitStack() as stack:
            owners=[stack.enter_context(packet_block(cfg,layout,path,pins[i],a.lib,arm,retain_layer=True))
                    for i,path in enumerate((a.base_package,a.packs/'1'))]
            for k in range(len(ids)):
                rec=packet_window(owners,rotary,values[k:k+1].float(),teacher[k],arm,k-1,ids[k],anchor)
                if k: rows.extend(rec)
                print(arm,'completed',k,'/',WINDOWS,flush=True)
        dump(a.out/(arm+'.json'),rows)
        results[arm]=summary(rows)
    dump(a.out/'result.json',dict(panel=SEAL,gpu=GPU,torch=torch.__version__,anchor=ANCHOR,
         script=sha256_file(Path(__file__)),rows={a_:sha256_file(a.out/(a_+'.json')) for a_ in results},
         results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('meta','lib','first','second','base-package','packs','depth-panel','anchor','panel','out'):
        p.add_argument('--'+n,type=Path,required=True)
    with wsl.gpu_lock(GPU):
        run(p.parse_args())
