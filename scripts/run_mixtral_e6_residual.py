"""Real E6 W6 intervention, natural rollout plus an isolated same-history counterfactual."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch
from transformers import DynamicCache, MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRotaryEmbedding

from harpq import mixtral_wsl as wsl
from harpq.checkpoint_block import ATTN, checkpoint_calls
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_e6_holdout import DECODE, LENGTH, PREFILL, WINDOWS
from harpq.mixtral_e6_residual import expert_depths, recovery
from harpq.mixtral_plan import CONFIG_SHA, FIRST_SHA
from harpq.mixtral_vo import stage
from mistral_mixed_inputs import device_settings
from mixtral_token29 import GPU, PINS
from mixtral_token29_block0 import packet_block
from prepare_mixtral_block import dump, geometry, require
from run_mixtral_e6_holdout import SEAL, STEPS, attend, gate1

PRIOR = '446eb5d019e04d1db086a6b0c056f8e55677e364396c452fb509e727e41b633c'
MODES = ('base','fixed','fit')


def run_case(a,cfg,layout,pins,rotary,emb,ids,prior,arm,mode,histories,budget=None):
    upgrade = mode != 'base'
    out, probes = [], []
    inputs, live_logits = sha256(), sha256()
    if budget: budget.start()
    with ExitStack() as stack:
        owners = [stack.enter_context(packet_block(cfg,layout,path,pins[i],a.lib,arm,
                  retain_layer=True,e6_fit=i==0 and mode=='fit',
                  cache_factory=budget.factory(i) if budget else None))
                  for i,path in enumerate((a.base_package,a.packs/'1'))]
        (b0,a0,e0),(b1,a1,e1) = owners
        gate = b1.block_sparse_moe.moe.gate
        e0.matrix_prefixes = expert_depths(upgrade)
        print('E6_BEGIN',arm,mode,file=sys.stderr,flush=True)
        for j in range(WINDOWS):
            c0,c1 = DynamicCache(),DynamicCache()
            for pos,n in STEPS:
                for owner in (a0,a1):
                    owner.matrix_prefixes = {k:stage(k,3 if not pos else int(arm[-1])) for k in ATTN}
                z = attend(b0,rotary,emb[j:j+1,pos:pos+n].contiguous(),c0,pos)
                h = b0.post_attention_layernorm(z)
                inputs.update(h.cpu().contiguous().numpy().tobytes())
                m,logits = b0.block_sparse_moe(h)
                routes = logits.float().softmax(-1).topk(2).indices.tolist()
                require(a0.names+e0.names==[k for k,_ in checkpoint_calls(routes)],'inactive expert call')
                x = z+m
                live,l1 = gate1(b1,gate,rotary,x,c1,pos)
                live_logits.update(l1.cpu().contiguous().numpy().tobytes())
                if budget: budget.sample()
                require(a1.names==list(ATTN) and not e1.names and not any(e1.session.opens),'block-1 dispatch')
                for owner in (a0,e0,a1):
                    owner.names.clear()
                if pos:
                    row = prior[len(out)]
                    require((j,pos,int(ids[j,pos]),routes[0])==(row['window'],row['pos'],row['token'],row['q0']),
                            'unpaired input or block-0 router drift')
                    if not upgrade:
                        require(live[0]==row['q1'],'failed archived W4 replay')
                    out.append(dict(window=j,pos=pos,live=live[0],matched=row['q1']))
                    if upgrade and 6 in routes[0]:
                        probes.append((len(out)-1,j,pos,x.cpu() if budget else x))
            if not upgrade:
                histories.append(tuple(t.cpu() if budget else t for t in (c1.key_cache[0],c1.value_cache[0])))
            if (j+1)%4==0:
                print(arm,mode,j+1,'/',WINDOWS,flush=True)
        torch.cuda.synchronize()
        print('E6_END',arm,mode,file=sys.stderr,flush=True)
        counts={k:dict(owner.counts) for k,owner in [('attention0',a0),('attention1',a1),('experts0',e0)]}
        memory=budget.finish() if budget else None
        # Probe calls occur *after* counters/trace close, with no change to measured rollout.
        for i,j,pos,x in probes:
            k,v=histories[j]; past=DynamicCache()
            past.update(k[:,:,:pos].contiguous().to(emb.device),v[:,:,:pos].contiguous().to(emb.device),0)
            top,_=gate1(b1,gate,rotary,x.to(emb.device),past,pos)
            out[i]['matched']=top[0]
            require(a1.names==list(ATTN),'probe dispatch'); a1.names.clear()
    gold,base,oracle=([r[k] for r in prior] for k in ('bf1','q1','patched'))
    scores={k:recovery(gold,base,oracle,[r[k] for r in out]) for k in ('live','matched')}
    dump(a.out/f'{arm}-{mode}.json',out)
    return dict(counts=counts,scores=scores,inputs=inputs.hexdigest(),logits=live_logits.hexdigest(),
                rows=sha256_file(a.out/f'{arm}-{mode}.json'),active=sum(6 in r['q0'] for r in prior),
                **({'memory':memory} if budget else {}))


@torch.inference_mode()
def run(a):
    wsl.check_idle(GPU); wsl.verify_cuda_mask(GPU); device_settings()
    require(torch.cuda.device_count()==1 and torch.__version__=='2.7.1+cu126' and
            sha256_file(a.lib)==wsl.TRACE_SHA,'runtime mismatch')
    seal=json.loads(bound_bytes(a.panel/'seal.json',SEAL,65536))
    ids=np.load(BytesIO(bound_bytes(a.panel/'ids.npy',seal['ids'],1<<20)),allow_pickle=False)
    require(ids.shape==(WINDOWS,LENGTH) and ids.dtype==np.int64,'unexpected panel geometry')
    prior=json.loads(bound_bytes(a.prior/'result.json',PRIOR,65536))
    require(prior['gpu']==GPU and prior['panel']==SEAL,'previous report mismatch')
    pins=json.loads(bound_bytes(a.packs/'pins.json',PINS,65536))
    cd=json.loads(bound_bytes(a.meta/'config.json',CONFIG_SHA,65536)); layout=geometry(cd)
    cfg=MixtralConfig.from_dict(cd); cfg._attn_implementation='eager'
    rotary=MixtralRotaryEmbedding(cfg,device='cuda')
    require(sha256_file(a.first)==FIRST_SHA,'embedding source mismatch')
    with safe_open(a.first,framework='pt',device='cpu') as f:
        table=f.get_slice('model.embed_tokens.weight')
        require(table.get_dtype()=='BF16' and table.get_shape()==[32000,4096],'wrong embedding')
        emb=torch.stack([torch.cat([table[int(i):int(i)+1] for i in row]) for row in ids]).float().cuda()
    a.out.mkdir(mode=0o700)
    report={}
    if getattr(a,'budget_calibration',None):
        from mixtral_e6_budget_worker import Budget, frozen_donor, E6_REFERENCE
        plan=frozen_donor(a.budget_calibration)
        previous=json.loads(bound_bytes(a.budget_reference/'result.json',E6_REFERENCE,65536))
        require(previous['panel']==SEAL and previous['prior']==PRIOR and previous['pins']==PINS,'wrong E6 archive')
    for arm in ('trace33','trace32'):
        old=json.loads(bound_bytes(a.prior/(arm+'.json'),prior['rows'][arm],1<<20))
        require(len(old)==WINDOWS*DECODE,'wrong panel size')
        res=report[arm]={}; hist=[]
        for mode in (('base','fixed','swap') if a.budget_calibration else MODES):
            budget=Budget(plan['donor'],mode=='swap') if a.budget_calibration else None
            res[mode]=run_case(a,cfg,layout,pins,rotary,emb,ids,old,arm,mode,hist,budget)
            require(res[mode]['inputs']==res['base']['inputs'],'changed actual expert input')
            if budget:
                reference=previous['arms'][arm]['fixed' if mode=='swap' else mode]
                require(all(res[mode][k]==reference[k] for k in ('inputs','logits','rows','scores')),
                        'changed archived logits/activation/paired routes')
        require(all(res['fixed'][k]==res['swap' if a.budget_calibration else 'fit'][k] for k in ('logits','rows','scores')),
                'cache budget changed numerical result')
    dump(a.out/'result.json',dict(arms=report,panel=SEAL,prior=PRIOR,gpu=GPU,library=wsl.TRACE_SHA,
         pins=PINS,script=sha256_file(Path(__file__)),
         **({'plan':plan,'e6_reference':E6_REFERENCE} if a.budget_calibration else {})))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('lib','meta','first','base-package','packs','prior','panel','out'):
        p.add_argument('--'+n,required=True,type=Path)
    p.add_argument('--budget-calibration',type=Path)
    p.add_argument('--budget-reference',type=Path)
    args=p.parse_args()
    require(bool(args.budget_calibration)==bool(args.budget_reference),'budget mode requires both archives')
    with wsl.gpu_lock(GPU):
        run(args)
