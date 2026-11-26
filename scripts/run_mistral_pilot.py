"""Pinned Mistral pilot. Reference and native streaming must be different processes."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer,MistralConfig,MistralForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
from harpq.device_projection_evidence import checked_file
from harpq.integrity import sha256_file
from harpq.mistral_spec import REVISION,PROMPT_IDS,TOKENIZER_FILES,names,check_layer_gate
from harpq.streamed_protocol import BUDGETS
from harpq.streamed_tinyllama import PacketLinear
from harpq.torch_projection import ProjectionSession

MISTRAL_BUDGETS = {**BUDGETS, 'split512': (256 << 20, 256 << 20)}


def read(p): return json.loads(p.read_text())
def save(p,v):
    with p.open('x') as f: json.dump(v,f,sort_keys=True,allow_nan=False)


class RequestedEmbedding(torch.nn.Module):
    """Token IDs may cross to the host; all model activations, output head and KV stay on GPU."""
    def __init__(self,store):
        super().__init__()
        self.store=store
        self.h2d_bytes=0

    def forward(self,ids):
        if not ids.is_cuda or ids.dtype!=torch.int64 or ids.ndim!=2 or not 1<=ids.numel()<=64:
            raise ValueError('expected bounded CUDA token IDs')
        data=self.store.gather(ids.reshape(-1).tolist())
        host=torch.frombuffer(bytearray(data),dtype=torch.float32).reshape(*ids.shape,self.store.cols).pin_memory()
        result=host.to(ids.device)
        self.h2d_bytes+=len(data)
        return result


class RequestedHead(torch.nn.Module):
    """All vocabulary logits on CUDA; only one verified block of weights at a time."""
    def __init__(self,store):
        super().__init__()
        self.store=store
        self.h2d_bytes=0

    def forward(self,x):
        s=self.store
        if (not x.is_cuda or x.dtype!=torch.float32 or x.ndim!=3 or x.shape[0]!=1
                or not 1<=x.shape[1]<=8 or x.shape[2]!=s.cols):
            raise ValueError('expected bounded single-request CUDA hidden states')
        shape=(s.step,s.cols)
        host=torch.empty(shape,dtype=torch.bfloat16,pin_memory=True)
        packed=torch.empty(shape,dtype=torch.bfloat16,device=x.device)
        weight=torch.empty(shape,dtype=torch.float32,device=x.device)
        out=x.new_empty((*x.shape[:-1],s.rows))
        def project(start,buf):
            host.copy_(torch.frombuffer(buf,dtype=torch.bfloat16).view(shape))
            # One reusable pinned slot: wait for its H2D copy before allowing reuse.
            packed.copy_(host,non_blocking=False);self.h2d_bytes+=s.slab_bytes
            weight.copy_(packed)
            out[...,start:start+s.step].copy_(torch.nn.functional.linear(x,weight))
        s.consume(project)
        return out


def build(root,full,session,library,*,oracle_source=None,embedding_store=None,head_store=None):
    r=read(root/'receipt.json')
    if r['revision']!=REVISION or r['full']!=full: raise ValueError('wrong receipt')
    m=read(checked_file(root/'weights'/'manifest.json',r['manifest_sha256']))
    checked_file(root/'config.json',r['config_sha256'])
    if full:
        if set(r['tokenizer_sha256'])!=TOKENIZER_FILES.keys(): raise ValueError('unexpected tokenizer files')
        for f,h in r['tokenizer_sha256'].items(): checked_file(root/f,h)
    projections,common=names(full)
    shapes={e['id']:tuple(e['original_shape']) for e in m['matrices']}
    if shapes.keys()!=projections or r['shared'].keys()!=common: raise ValueError('unexpected parameter inventory')
    cfg=MistralConfig.from_pretrained(root,local_files_only=True)
    if embedding_store is not None and (not full or session is None or cfg.tie_word_embeddings):
        raise ValueError('row embedding requires full native Mistral with an independent output head')
    if head_store is not None and (embedding_store is None or not full or session is None or cfg.tie_word_embeddings):
        raise ValueError('streamed head requires native Mistral with separate input and output weights')
    cfg._attn_implementation='eager'
    with torch.device('meta'): net=MistralForCausalLM(cfg)
    state=SimpleNamespace(session=session,prefix=2,counts=Counter(),memory=Counter(),names=[])
    if session is None:
        from harpq.mistral_packing import native_checksum
        from harpq.oracle_weights import PackedOracleWeights
        from harpq.oracle_linear import OneMatrixOracle,OracleLinear
        source=(PackedOracleWeights(root/'weights',shapes,checksum=native_checksum(library))
                if oracle_source is None else oracle_source)
        state.one_matrix=OneMatrixOracle(source)
    elif oracle_source is not None:
        raise ValueError('dense oracle source forbidden in streaming mode')
    order=[n for n,_ in net.named_modules() if n in projections]
    if len(order)!=len(projections): raise ValueError('incomplete model')
    for n in order:
        old=net.get_submodule(n)
        if old.bias is not None or tuple(old.weight.shape)!=shapes[n]: raise ValueError(n)
        parent,key=n.rsplit('.',1)
        setattr(net.get_submodule(parent),key,PacketLinear(n,*shapes[n],state) if session else OracleLinear(n,state))
    for n,s in r['shared'].items():
        parent,key=n.rsplit('.',1); owner=net.get_submodule(parent)
        if n=='lm_head.weight' and head_store is not None:
            if s['sha256']!=head_store.source_sha or tuple(owner.weight.shape)!=(head_store.rows,head_store.cols):
                raise ValueError('output head does not belong to this model')
            net.lm_head=RequestedHead(head_store)
            continue
        if n=='model.embed_tokens.weight' and embedding_store is not None:
            if (s['sha256']!=embedding_store.source_sha or tuple(owner.weight.shape)!=
                    (embedding_store.rows,embedding_store.cols)):
                raise ValueError('embedding index does not belong to this model')
            net.model.embed_tokens=RequestedEmbedding(embedding_store)
            continue
        with safe_open(checked_file(root/s['file'],s['sha256']),framework='pt') as f:
            w=f.get_tensor(n)
            if w.dtype!=torch.float32 or w.shape!=getattr(owner,key).shape: raise ValueError(n)
            setattr(owner,key,torch.nn.Parameter(w.cuda(),requires_grad=False))
    net.model.rotary_emb=MistralRotaryEmbedding(cfg,device='cuda')
    active=net if full else net.model.layers[0]
    if any(not x.is_cuda or x.dtype!=torch.float32 for x in (*active.parameters(),*active.buffers())):
        raise ValueError('active module contains non-CUDA FP32 tensor')
    return net.eval(),state,order


def block_run(net,state,order,out):
    rng=torch.Generator().manual_seed(47104)
    def sample(shape): return torch.randn(shape,generator=rng,dtype=torch.float32).cuda()
    x=sample((1,1,4096)); k=sample((1,8,2,128)); v=sample((1,8,2,128))
    pos=torch.tensor([[2]],device='cuda')
    ys=[]; keys=[]; values=[]; calls=[]
    for p in (1,2,3,4):
        state.prefix=p; state.names.clear()
        cache=DynamicCache(); cache.update(k.clone(),v.clone(),0)
        y=net.model.layers[0](x,past_key_value=cache,use_cache=True,position_ids=pos,
            cache_position=pos.view(-1),position_embeddings=net.model.rotary_emb(x,pos))[0]
        if state.names!=order: raise ValueError('block projection order')
        ys.append(y.view(-1).cpu().numpy()); calls.append(len(state.names))
        keys.append(cache.key_cache[0][:,:,-1,:].cpu().numpy())
        values.append(cache.value_cache[0][:,:,-1,:].cpu().numpy())
    np.savez(out/'block.npz',y=np.stack(ys),k=np.stack(keys),v=np.stack(values))
    return dict(calls=calls,prefixes=[1,2,3,4],seed=47104)


def generate(root,net,state,order,out,traffic):
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    prompt=tok.encode('The sky is',add_special_tokens=True)
    if tuple(prompt)!=PROMPT_IDS: raise ValueError('pinned tokenizer/prompt mismatch')
    ids=torch.tensor([prompt],device='cuda')
    cache=DynamicCache(); steps=[]; logits_log=[]; tokens=[]; intervals=[]
    torch.cuda.synchronize(); start=last=time.perf_counter()
    for j in range(len(prompt)+3):
        x=ids[:,j:j+1] if j<len(prompt) else next_token
        state.names.clear(); state.counts.clear()
        result=net(input_ids=x,past_key_values=cache,return_dict=True,use_cache=True)
        cache=result.past_key_values; logits=result.logits.view(-1)
        kv=tuple(cache.key_cache)+tuple(cache.value_cache)
        if (state.names!=order or len(kv)!=64 or not logits.is_cuda or logits.numel()!=32000
            or any(t.shape!=(1,8,j+1,128) or t.device!=logits.device or t.dtype!=torch.float32 for t in kv)):
            raise ValueError('incorrect model coverage, vocabulary, or GPU KV')
        if j>=len(prompt)-1:
            next_token=logits.argmax().reshape(1,1); tokens.append(next_token.item())
            now=time.perf_counter(); intervals.append(now-last); last=now
        if not traffic: logits_log.append(logits.cpu().numpy().copy())
        steps.append(dict(kv_bytes=sum(t.nbytes for t in kv),calls=len(state.names),prefix=state.prefix,counts=dict(state.counts)))
    if not traffic: np.save(out/'logits.npy',np.stack(logits_log),allow_pickle=False)
    return dict(prompt=prompt,tokens=tokens,text=tok.decode(prompt+tokens),steps=steps,
                intervals_s=intervals if traffic else None,elapsed_s=time.perf_counter()-start)


def run(a):
    if a.traffic and (not a.full or a.mode!='stream'): raise ValueError('traffic requires full streaming')
    if a.selective_base and a.mode!='stream': raise ValueError('base selection requires streaming')
    full=a.full; root=a.root/('full' if full else 'block')
    if full: check_layer_gate(read(a.root/'layer0-pass.json'))
    out=a.output; out.mkdir(mode=0o700)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'; os.environ['HF_HUB_OFFLINE']='1'
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    session=ProjectionSession(a.library,root/'weights',*MISTRAL_BUDGETS[a.budget],
                              selective_base=a.selective_base) if a.mode=='stream' else nullcontext(None)
    with session as active, torch.inference_mode():
        net,state,order=build(root,full,active,a.library)
        torch.cuda.synchronize(); setup=time.perf_counter()-start; torch.cuda.reset_peak_memory_stats()
        data=generate(root,net,state,order,out,a.traffic) if full else block_run(net,state,order,out)
        report=dict(mode=a.mode,full=full,budget=a.budget if active else None,traffic=a.traffic,
                    receipt_sha256=sha256_file(root/'receipt.json'),library_sha256=sha256_file(a.library),
                    device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,native_memory=dict(state.memory),
                    setup_s=setup,**data)
        report['selective_base']=a.selective_base
        save(out/'report.json',report)
        print(a.mode,'full' if full else 'block',data.get('tokens',data.get('calls')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','library','output'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--mode',choices=['reference','stream'],required=True);p.add_argument('--full',action='store_true')
    p.add_argument('--traffic',action='store_true'); p.add_argument('--budget',choices=MISTRAL_BUDGETS,default='zero')
    p.add_argument('--selective-base',action='store_true')
    run(p.parse_args())
