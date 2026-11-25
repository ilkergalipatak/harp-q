"""Greedy Mistral generation with a per-forward aligned weight-read budget and GPU KV."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from harpq.integrity import sha256_file
from harpq.mistral_mixed import block_schedule,budget_arm
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import policies,device_settings
from run_mistral_pilot import build,save


def generate(root,pilot,lib,out,limit,prompt,new_tokens,eligible):
    modes,cost=policies(root,pilot)
    if cost!=(368,57941184,59310080):raise ValueError('unsupported model for budget prediction')
    budget_arm(limit,False,eligible)
    if not 1<=new_tokens<=32:raise ValueError('expected 1..32 new tokens')
    device_settings()
    tok=AutoTokenizer.from_pretrained(pilot/'full',local_files_only=True)
    prompt_ids=tok.encode(prompt,add_special_tokens=True)
    if not 1<=len(prompt_ids)<=128 or len(prompt_ids)+new_tokens>256:raise ValueError('invalid prompt length')
    ids=torch.tensor([prompt_ids],device='cuda');out.mkdir(mode=0o700)
    steps=[];tokens=[];raw=[];cap=256<<20
    with torch.inference_mode(),ProjectionSession(lib,pilot/'full/weights',cap,cap,selective_base=True) as sess:
        net,state,order=build(pilot/'full',True,sess,lib);cache=DynamicCache()
        for t in range(len(prompt_ids)+new_tokens-1):
            before=sess.resident_bytes()
            if before not in ((0,0),(cap,cap)):raise ValueError('unexpected partial base residency')
            warm=before==(cap,cap)
            arm,predicted=budget_arm(limit,warm,eligible)
            x=ids[:,t:t+1] if t<len(prompt_ids) else next_token
            state.names.clear();state.counts.clear()
            with block_schedule(net.model.layers,state,modes[arm]):
                ret=net(input_ids=x,past_key_values=cache,use_cache=True)
            cache=ret.past_key_values; kv=tuple(cache.key_cache)+tuple(cache.value_cache)
            c=dict(state.counts); n=64+len(modes[arm]); after=sess.resident_bytes()
            if (state.names!=order or len(kv)!=64 or any(not v.is_cuda or v.dtype!=torch.float32
                    or v.shape!=(1,8,t+1,128) for v in kv) or after!=(cap,cap)
                    or (c['chunks'],c['requests'],c['ssd_physical'],c['weight_h2d'],c['ssd_logical'],
                        c['gpu_hits'],c['ram_hits'],c['gpu_evictions'],c['ram_evictions'])
                     !=(cost[0]*n,cost[0]*n,predicted,cost[1]*n-267407360*warm,cost[1]*n-499163136*warm,
                        1024*warm,1024*warm,0,0) or c['ssd_physical']>limit):
                raise ValueError('weight budget, occupancy or KV contract violated')
            logits=ret.logits.view(-1)
            if t>=len(prompt_ids)-1:
                next_token=logits.argmax().view(1,1);tokens.append(next_token.item())
            raw.append(logits.cpu().numpy().copy())
            steps.append(dict(arm=arm,expected_reads=predicted,before=before,after=after,counts=c))
    np.save(out/'logits.npy',np.stack(raw))
    save(out/'report.json',dict(plan_sha256=sha256_file(root/'plan.json'),library_sha256=sha256_file(lib),
         budget=limit,eligible=list(eligible),prompt_ids=prompt_ids,tokens=tokens,text=tok.decode(prompt_ids+tokens),steps=steps,
         logits_sha256=sha256_file(out/'logits.npy')))
    print(tok.decode(prompt_ids+tokens),tokens,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','pilot','library','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--aligned-read-budget-bytes',type=int,default=4<<30)
    p.add_argument('--prompt',default='The sky is');p.add_argument('--tokens',type=int,default=4)
    p.add_argument('--eligible',nargs='+',choices=('w4','cal8','cal16','w6'),required=True,
                   help='only these explicitly accepted precision tiers may run; byte budget is not a quality gate')
    a=p.parse_args();generate(a.root,a.pilot,a.library,a.output,a.aligned_read_budget_bytes,a.prompt,a.tokens,a.eligible)
