"""Read-only sustained-panel referee. Never synthesize a missing trial or discard an EOS."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from budget_scope import save
from embedding_row_pilot import WEIGHTS,require
from harpq.direct_head import MISTRAL_HEAD_PROBE
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE,DEMAND_TABLE
from harpq.row_clock import PROMPTS,clock_metrics,expected_history
from packet_clock import PINS,PRIOR,check_pairs,packet_cases

SOURCE='b15f5e7c0725d5679fe093c398b39539b149099a'
CAP=4<<30
HEAD=250<<20
UNIT=59310080


def read(f):return json.loads(f.read_bytes())


def check_step(s,ids,phase):
    require(all(type(i) is int and 0<=i<32000 for i in ids) and 1<=len(ids)<=8,'invalid input rows')
    pages={p for i in ids for p in range((104+16384*i)//4096,(103+16384*(i+1))//4096+1)}
    rows=4096*len(pages);returned=sum(min(4096,104+32000*16384-p*4096) for p in pages)
    base=s['quotes'][1];n=min(32,(CAP-base-rows-HEAD)//UNIT)
    order=sorted(range(32),key=lambda i:f'{i:05b}'[::-1])
    packet=base+n*UNIT
    require((s['phase'],s['members'],s['columns'])==(phase,[0],len(ids)) and
            all(type(q) is int and q>=0 and q%4096==0 for q in s['quotes']) and
            s['quotes']==[base+(j-1)*32*UNIT for j in range(4)] and 0<=n<=32 and
            s['combined_quotes']==[q+rows+HEAD for q in s['quotes']] and
            s['w6_layers']==sorted(order[:n]) and s['layer_stage_bytes']==UNIT and
            s['prefix']==(2 if n==0 else 3 if n==32 else None) and s['fallback_projections']==0 and
            s['charged']==s['completed']==s['packet_quote']==packet and
            s['row_io']==dict(quoted=rows,charged=rows,returned=returned) and
            s['head_io']==dict(quoted=HEAD,charged=HEAD,returned=HEAD,verified_slabs=250) and
            s['combined_charged']==packet+rows+HEAD<=CAP,'wrong schedule, physical reads or admission')
    return s['combined_charged']


def trial(panel,i,prompt):
    d=panel/f'case-{i:02d}';s=read(d/'scope.json');m=read(d/'model.json');r=m['result']
    case=packet_cases()[i];_,h,_,arm=case
    require(s['i']==i and s['case']==list(case) and s['rc']==s['oom']==0 and 0<s['peak']<=h<<30
            and s['probe']==[0,2,0] and min(s['pages'],s['index_pages'],s['head_pages'])>0 and
            s['group']==m['group'] and s['group'].startswith('run-') and
            (s['package'],s['index'],s['head'],s['lib'])==(PACKAGE,MISTRAL_INDEX,MISTRAL_HEAD_PROBE,PINS[arm])
            and m['gpu']=='NVIDIA GeForce RTX 4090','wrong model, native library, envelope or process')
    events=[json.loads(line) for line in (d/'tokens.jsonl').read_text().splitlines()]
    tokens=r['token_ids'];clocks=clock_metrics(s['start'],events,tokens)
    blocks=m['block_bytes_from_open'];inputs=m['inputs'];ng=(len(prompt)+7)//8
    require(s['events']==sha256_file(d/'tokens.jsonl') and events[-1][2]<=s['end']
            and len(blocks)==len(tokens) and blocks[0]>0 and sorted(blocks)==blocks
            and inputs==expected_history(prompt,tokens) and len(inputs)==len(r['read_steps']) and
            r['prompt_groups']==list(map(len,inputs[:ng])) and r['prompt_tokens']==len(prompt)
            and (r['model'],r['opening'],r['direct_source'],r['ram_layout'])==('mistral-repaired','demand','extent','compact')
            and r['eligible_prefixes']==[2,3] and r['aligned_read_budget_bytes']==CAP and
            r['trusted_demand_sha256']==DEMAND_TABLE and r['cache_mib']==[1152,256 if h==2 else 1280],
            'changed inputs, clock or operating point')
    scores=np.load(d/'scores.npy',allow_pickle=False,mmap_mode='r')
    require(sha256_file(d/'scores.npy')==m['scores'] and scores.dtype==np.float32 and
            scores.shape==(len(prompt)+len(tokens)-1,32000) and np.isfinite(scores).all() and
            scores[len(prompt)-1:].argmax(-1).tolist()==tokens,'invalid full-vocabulary scores')
    steps=r['read_steps'];aligned=sum(check_step(v,x,'prompt' if j<ng else 'decode')
                                      for j,(v,x) in enumerate(zip(steps,inputs,strict=True)))
    row_h2d=16384*sum(map(len,inputs));head_bytes=HEAD*len(steps)
    require(r['embedding_rows']==dict(index_sha256=MISTRAL_INDEX,resident_table_bytes=0,
            payload_bytes=16384*sum(len(set(x)) for x in inputs),h2d_bytes=row_h2d,
            aligned_submitted_bytes=sum(v['row_io']['charged'] for v in steps)) and
            r['output_head']==dict(probe_sha256=MISTRAL_HEAD_PROBE,open_header_bytes=4096,
            h2d_bytes=head_bytes,resident_matrix_bytes=0,aligned_submitted_bytes=head_bytes,
            gpu_weight_scratch_bytes=3<<20),'wrong row or head transfers')
    for phase,ss in [('prompt',steps[:ng]),('decode',steps[ng:])]:
        traffic=r['traffic'][phase]
        require(sum(v['completed'] for v in ss)==traffic.get('ssd_physical',0) and
                not traffic.get('fallback_projections',0) and (not ss or traffic['weight_h2d']>0),
                'missing projection I/O')
    signature=hashlib.sha256(json.dumps([r,inputs,m['scores']],sort_keys=True,allow_nan=False).encode()).hexdigest()
    return dict(case=list(case),group=s['group'],start=s['start'],end=s['end'],signature=signature,
                clocks=clocks,scores=m['scores'],score_rows=len(scores),tokens=tokens,aligned=aligned,
                weight_h2d=sum(t.get('weight_h2d',0) for t in r['traffic'].values())+row_h2d+head_bytes,
                host_peak=s['peak'],torch_peak=m['torch_peak'],block_bytes=blocks[-1],
                scope=sha256_file(d/'scope.json'),model=sha256_file(d/'model.json'))


def prompt_ids():
    from transformers import AutoTokenizer
    require(sha256_file(WEIGHTS/'receipt.json')==PACKAGE,'different package')
    require(all(sha256_file(WEIGHTS/n)==sha for n,sha in read(WEIGHTS/'receipt.json')['tokenizer_sha256'].items()),
            'different tokenizer')
    tok=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False)
    require(tok.eos_token_id==2,'unexpected EOS')
    return [tok.encode(t,add_special_tokens=True,truncation=False) for t in PROMPTS]


def audit(panel):
    plan=read(panel/'plan.json');cases=packet_cases()
    require(plan['source']==SOURCE and plan['packet_prior']==PRIOR and plan['prompts']==list(PROMPTS)
            and plan['cases']==list(map(list,cases)),'different study')
    ids=prompt_ids();runs=[trial(panel,i,ids[p]) for i,(p,_,_,_) in enumerate(cases)]
    require(len({r['group'] for r in runs})==len(runs) and all(a['end']<b['start'] for a,b in zip(runs,runs[1:])),
            'shared or overlapping cgroups')
    return dict(plan=sha256_file(panel/'plan.json'),prompt_ids=ids,results=check_pairs(runs),runs=runs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('panel',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();save(a.out,audit(a.panel))
