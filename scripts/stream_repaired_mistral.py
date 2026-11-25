"""Four-token smoke of the merged repaired Mistral family with a live 4 GiB/forward read limit."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from audit_compact_budget import bound,read,require
from check_routed_experts import block_bytes
from harpq.forward_read_limit import ForwardReadLimit
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_spec import PROMPT_IDS
from harpq.oracle_weights import PackedOracleWeights
from harpq.torch_projection import ProjectionSession
from harpq.w4_confirmation import CANDIDATE
from mistral_mixed_inputs import device_settings
from replay_read_limit import ScheduledDense
from run_mistral_pilot import build,save


@torch.inference_mode()
def run(a):
    device_settings();root=a.pilot/'full';weights=a.family/'weights'
    r=read(bound(root/'receipt.json',RECEIPT_SHA));family=read(bound(a.family/'family.json',a.family_sha))
    org=read(bound(root/'weights/manifest.json',r['manifest_sha256']))
    cat=read(bound(weights/'manifest.json',family['manifest']))
    require(family['original']==RECEIPT_SHA and family['frozen_w4']==CANDIDATE and family['packets']==47104 and
            cat['matrices']==org['matrices'] and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong model family')
    a.out.mkdir(mode=0o700)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    prompt=tok.encode('The sky is',add_special_tokens=True);require(tuple(prompt)==PROMPT_IDS,'wrong tokenizer')
    report=dict(family=a.family_sha,library=sha256_file(a.library),prompt=prompt,mode=a.mode)
    if a.mode=='stream':
        cap=4<<30;policy=ForwardReadLimit(cap,[2,3]);cache=DynamicCache();out=[];ids=[];io=[]
        with ProjectionSession(a.library,weights,256<<20,1280<<20,selective_base=True,compact_ram=True,
                               reuse_stage_source=True,extent_reads=True) as s:
            net,st,order=build(root,True,s,a.library);st.prefill=True
            z=torch.tensor([prompt],device='cuda')
            for i in range(4):
                st.names.clear();st.counts.clear();before=block_bytes()
                result=policy.run(s,st,'decode' if i else 'prompt',(0,),z.shape[1],
                                  lambda:net(input_ids=z,past_key_values=cache,use_cache=True))
                observed=block_bytes()-before
                kv=tuple(cache.key_cache)+tuple(cache.value_cache);charged=policy.steps[-1]['charged']
                require(policy.steps[-1]['prefix']==(3 if i else 2) and charged==(4048015360 if i else 3795845120)
                        and observed>=charged and st.counts['weight_h2d']==(5294946304 if i else 3708235776)
                        and st.names==order and len(order)==224 and result.past_key_values is cache and
                        not st.counts.get('fallback_projections',0) and len(kv)==64 and
                        all(t.shape==(1,8,4+i,128) and t.dtype==torch.float32 and t.is_cuda for t in kv),
                        'wrong JIT prefix, actual bytes, packet path or KV')
                out.append(result.logits[0].cpu().numpy());z=result.logits[:,-1].argmax(-1).view(1,1)
                ids.append(z.item());io.append(dict(block_bytes=observed,h2d=st.counts['weight_h2d'],kv=sum(t.nbytes for t in kv)))
                if ids[-1]==tok.eos_token_id:break
        y=np.concatenate(out);report.update(steps=policy.steps,io=io,tokens=ids,text=tok.decode(ids))
    else:
        s=read(a.stream/'report.json')
        require(s['family']==a.family_sha and s['library']==report['library'] and s['mode']=='stream'
                and s['prompt']==prompt and 1<=len(s['tokens'])<=4 and
                (len(s['tokens'])==4 or s['tokens'][-1]==tok.eos_token_id),'different generation or incomplete run')
        ids=prompt+s['tokens'][:-1];sizes={m['id']:tuple(m['original_shape']) for m in cat['matrices']}
        # Independent dequantization from the new family; no native session, no KV reuse.
        src=PackedOracleWeights(weights,sizes,checksum=native_checksum(a.library))
        net,st,order=build(root,True,None,a.library,oracle_source=src)
        st.dense_spans=[(0,len(prompt),2)]+([(len(prompt),len(ids),3)] if len(ids)>len(prompt) else [])
        for n in order:
            parent,key=n.rsplit('.',1);setattr(net.get_submodule(parent),key,ScheduledDense(n,st))
        res=net(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
        y=res.logits[0].cpu().numpy();native=np.load(bound(a.stream/'logits.npy',s['logits']),allow_pickle=False)
        require(st.names==order and res.past_key_values is None and y.shape==native.shape==(len(ids),32000)
                and np.allclose(native,y,atol=.002,rtol=.002) and np.array_equal(y.argmax(-1),native.argmax(-1))
                and y[len(prompt)-1:].argmax(-1).tolist()==s['tokens'],'dense mixed-history generation mismatch')
        report.update(max_abs=float(abs(native-y).max()),tokens=s['tokens'],stream=sha256_file(a.stream/'report.json'))
    np.save(a.out/'logits.npy',y,allow_pickle=False);report['logits']=sha256_file(a.out/'logits.npy')
    save(a.out/'report.json',report);print(a.mode,report['tokens'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('stream','replay'))
    for k in ('pilot','family','library','stream','out'):p.add_argument('--'+k,type=Path,required=k!='stream')
    p.add_argument('--family-sha',required=True);a=p.parse_args()
    if a.mode=='replay' and not a.stream:p.error('replay requires --stream')
    run(a)
