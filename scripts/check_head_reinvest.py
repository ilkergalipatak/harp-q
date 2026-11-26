"""Audit reuse of 448 MiB released by the head; compare traffic, not one-shot clocks."""
import argparse
import json
from pathlib import Path

from budget_scope import save
from check_stream_head import CAP,HEAD,UNIT
from embedding_row_pilot import WEIGHTS,LIB,require
from harpq.direct_head import MISTRAL_HEAD_PROBE
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS
from harpq.repaired_envelope import PACKAGE,DEMAND_TABLE
from row_clock_run import LIB_SHA

PRIOR_STREAM='bc1969186305b262e1b99c578e466e3555b23beb51e5e3ed18f34f98a03708a5'
PRIOR_RESIDENT='9147d0396c09b0a8a37c74023203445837f5f0515a4650390df04e7bfad8ce35'


def bound(f,pin):
    require(sha256_file(f)==pin,'sealed source differs')
    return json.loads(f.read_bytes())


def traffic(r):
    steps=r['read_steps'];out={}
    require(len(steps)==4 and r['embedding_rows']['h2d_bytes']==7*16384,'expected 4+1+1+1 input rows')
    require(sum(s.get('head_io',{}).get('charged',0) for s in steps)==r.get('output_head',{}).get('h2d_bytes',0),
            'head transfers differ from reads')
    for phase,part,ninputs in [('prompt',steps[:1],4),('decode',steps[1:],3)]:
        t=r['traffic'][phase];n=len(part)
        require(sum(s['completed'] for s in part)==t['ssd_physical'] and all(s['charged']==s['completed'] and
                s['combined_charged']==s['completed']+s['row_io']['charged']+s.get('head_io',{}).get('charged',0)
                for s in part),'native and combined read counters differ')
        aligned=sum(s['combined_charged'] for s in part)
        h2d=t['weight_h2d']+16384*ninputs+sum(s.get('head_io',{}).get('charged',0) for s in part)
        out[phase]=dict(aligned_per_forward=aligned/n,h2d_per_forward=h2d/n,packet_disk=t['ssd_physical'],
                        weight_h2d=h2d)
    return out


def audit(out,old_stream,old_resident):
    import numpy as np
    streams=bound(old_stream/'audit.json',PRIOR_STREAM);residents=bound(old_resident/'audit.json',PRIOR_RESIDENT)
    reports={}
    for host in (2,4):
        k=str(host);d=out/f'h{host}-reinvest';a=json.loads((d/'run.json').read_bytes());r=a['result']
        prev=bound(old_stream/f'h{host}-stream'/'run.json',streams[k]['lanes']['stream']['report'])
        old=bound(old_resident/f'h{host}'/'run.json',residents[k]['report'])
        require(a['package']==PACKAGE and a['library']==LIB_SHA and a['index']==MISTRAL_INDEX and a['lane']=='reinvest'
                and a['host']==host and a['mps_probe']==[0,2,0] and a['cold_pages']>0 and not a['oom']
                and 0<a['host_peak']<=host<<30 and r['cache_mib']==[1152,256 if host==2 else 1280]
                and r['aligned_read_budget_bytes']==prev['result']['aligned_read_budget_bytes']==old['result']['aligned_read_budget_bytes']==CAP
                and r['trusted_demand_sha256']==DEMAND_TABLE and r['output_head']['probe_sha256']==MISTRAL_HEAD_PROBE
                and sha256_file(d/'scores.npy')==a['scores'],'wrong comparison identity, faults, cap or weights')
        data=np.load(d/'scores.npy',allow_pickle=False)
        prior_scores=old_stream/f'h{host}-stream'/'scores.npy'
        require(sha256_file(prior_scores)==prev['scores'] and data.shape==(7,32000) and data.dtype==np.float32
                and np.isfinite(data).all() and data[3:].argmax(-1).tolist()==r['token_ids']
                and a['history']==[list(PROMPT_IDS),*[[i] for i in r['token_ids'][:-1]]],'invalid score history')
        ref=np.load(prior_scores,allow_pickle=False);same=[];order=sorted(range(32),key=lambda i:f'{i:05b}'[::-1])
        for i,(s,ids) in enumerate(zip(r['read_steps'],a['history'],strict=True)):
            base=s['quotes'][1]
            rows=len({p for t in ids for p in range((104+16384*t)//4096,(103+16384*(t+1))//4096+1)})*4096
            n=min(32,(CAP-base-rows-HEAD)//UNIT)
            require(n>=0 and s['w6_layers']==sorted(order[:n]) and s['quotes']==[base+(j-1)*32*UNIT for j in range(4)]
                    and s['combined_quotes']==[v+rows+HEAD for v in s['quotes']] and not s['fallback_projections']
                    and s['layer_stage_bytes']==UNIT and s['charged']==s['packet_quote']==base+n*UNIT
                    and s['row_io']==dict(quoted=rows,charged=rows,returned=rows)
                    and s['head_io']==dict(quoted=HEAD,charged=HEAD,returned=HEAD,verified_slabs=250)
                    and s['combined_charged']==base+n*UNIT+rows+HEAD<=CAP,'incomplete or over-budget placement')
            same.append(s['w6_layers']==prev['result']['read_steps'][i]['w6_layers'] and ids==prev['history'][i])
            if all(same):
                positions=slice(0,4) if not i else slice(3+i,4+i)
                require(np.array_equal(data[positions],ref[positions]),'cache placement changed an equal-precision score')
        require(same[0] and a['history'][0]==list(PROMPT_IDS),'cold precision must be identical')
        cases={}
        for name,run in [('resident704',old),('stream704',prev),('stream1152',a)]:
            v=run['result'];cases[name]=dict(traffic=traffic(v),w6=[len(s['w6_layers']) for s in v['read_steps']],tokens=v['token_ids'])
        reports[host]=dict(cases=cases,host_peak=a['host_peak'],mps_probe=a['mps_probe'],
                           report=sha256_file(d/'run.json'),scores=a['scores'])
    save(out/'audit.json',reports)


def dense(out):
    import torch
    import numpy as np
    from replay_read_limit import ScheduledDense
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    reports=json.loads((out/'audit.json').read_bytes());answer={}
    require(sha256_file(WEIGHTS/'receipt.json')==PACKAGE and sha256_file(LIB)==LIB_SHA
            and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong oracle')
    device_settings()
    with torch.inference_mode():
        net,state,order=build(WEIGHTS,True,None,LIB)
        class ReplayLayer(ScheduledDense):
            def forward(self,x):
                layer=int(self.name.split('.')[2])
                merged=[]
                for lo,hi,layers in spans:
                    prefix=3 if layer in layers else 2
                    if merged and merged[-1][2]==prefix:merged[-1]=(merged[-1][0],hi,prefix)
                    else:merged.append((lo,hi,prefix))
                self.state.dense_spans=merged
                return super().forward(x)
        for name in order:
            p,k=name.rsplit('.',1);setattr(net.get_submodule(p),k,ReplayLayer(name,state))
        for host in (2,4):
            k=str(host);d=out/f'h{host}-reinvest';r=bound(d/'run.json',reports[k]['report'])['result']
            steps=r['read_steps'];spans=[(0,4,steps[0]['w6_layers'])]+[(3+i,4+i,steps[i]['w6_layers']) for i in (1,2,3)]
            require(sha256_file(d/'scores.npy')==reports[k]['scores'],'native logits changed')
            state.names.clear();ids=[*PROMPT_IDS,*r['token_ids'][:-1]]
            y=net(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
            gold=y.logits[0].cpu().numpy();score=np.load(d/'scores.npy',allow_pickle=False)
            require(y.past_key_values is None and state.names==order and len(order)==224 and gold.shape==(7,32000)
                    and np.isfinite(gold).all() and np.allclose(gold,score,atol=.002,rtol=.002)
                    and np.array_equal(gold.argmax(-1),score.argmax(-1)),'dense score replay failed')
            with (d/'gold.npy').open('xb') as f:np.save(f,gold,allow_pickle=False)
            answer[k]=dict(max_abs=float(abs(gold-score).max()),scores=sha256_file(d/'gold.npy'),tokens=r['token_ids'])
    save(out/'dense.json',dict(audit=sha256_file(out/'audit.json'),hosts=answer))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('audit','dense'))
    p.add_argument('out',type=Path);p.add_argument('--stream',type=Path);p.add_argument('--resident',type=Path)
    a=p.parse_args()
    if a.mode=='audit':audit(a.out,a.stream,a.resident)
    else:dense(a.out)
