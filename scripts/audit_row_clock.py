"""Independent CPU audit; no aggregate on partial, inconsistent or failed cold trials."""
import argparse
import json
from pathlib import Path

import numpy as np
from budget_scope import save
from embedding_row_pilot import WEIGHTS,require
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE,DEMAND_TABLE
from harpq.row_clock import PROMPTS,cases,clock_metrics,decision,expected_history
from joint_row_audit import check_step
from row_clock_run import LIB_SHA

SOURCE='d2e0124f1630bdb01e63f222502b17f591ca8f82'


def read(path):return json.loads(path.read_bytes())


def trial(panel,i,prompt):
    d=panel/f'case-{i:02d}';s=read(d/'scope.json');m=read(d/'model.json');r=m['result']
    ids,h,rep,lane=cases()[i];direct=lane=='reinvest'
    require(s['case']==[ids,h,rep,lane] and s['i']==i and s['rc']==s['oom']==0 and 0<s['peak']<=h<<30
            and s['probe']==[0,2,0] and s['pages']>0 and s['index_pages']>0 and s['group']==m['group']
            and s['group'].startswith('run-') and (s['package'],s['index'],s['lib'])==(PACKAGE,MISTRAL_INDEX,LIB_SHA)
            and m['gpu']=='NVIDIA GeForce RTX 4090','wrong process or envelope')
    events=[json.loads(x) for x in (d/'tokens.jsonl').read_text().splitlines()]
    tokens=r['token_ids'];clocks=clock_metrics(s['start'],events,tokens)
    require(s['events']==sha256_file(d/'tokens.jsonl') and events[-1][2]<=s['end']
            and len(m['block_bytes_from_open'])==len(tokens) and m['block_bytes_from_open'][0]>0
            and sorted(m['block_bytes_from_open'])==m['block_bytes_from_open'],'missing timing or process counter')
    a=m['inputs'];ng=(len(prompt)+7)//8;steps=r['read_steps']
    require(a==expected_history(prompt,tokens) and len(a)==len(steps) and r['prompt_tokens']==len(prompt)
            and r['prompt_groups']==list(map(len,a[:ng])) and r['model']=='mistral-repaired'
            and r['opening']=='demand' and r['trusted_demand_sha256']==DEMAND_TABLE and
            r['aligned_read_budget_bytes']==4<<30 and r['eligible_prefixes']==[2,3] and
            (r['ram_layout'],r['direct_source'],r['cache_mib'])==('compact','extent',[704 if direct else 256,
            256 if h==2 else 1280]),'wrong model, inputs or budget')
    scorefile=d/'scores.npy';scores=np.load(scorefile,allow_pickle=False,mmap_mode='r')
    require(sha256_file(scorefile)==m['scores'] and scores.dtype=='float32' and
            scores.shape==(len(prompt)+len(tokens)-1,32000) and np.isfinite(scores).all()
            and scores[len(prompt)-1:].argmax(-1).tolist()==tokens,'scores or trajectory changed')
    total=0
    for j,(x,v) in enumerate(zip(a,steps,strict=True)):
        total+=check_step(dict(ids=x,ledger=v,row_bytes=16384*len(set(x)) if direct else 0,
                    counts=dict(ssd_physical=v['completed'])),direct,4<<30,'prompt' if j<ng else 'decode')
    for phase,part in [('prompt',steps[:ng]),('decode',steps[ng:])]:
        require(sum(x['completed'] for x in part)==r['traffic'][phase].get('ssd_physical',0)
                and not r['traffic'][phase].get('fallback_projections',0),'inconsistent native reads')
    if direct:
        require(r['embedding_rows']==dict(index_sha256=MISTRAL_INDEX,resident_table_bytes=0,
                payload_bytes=16384*sum(len(set(x)) for x in a),h2d_bytes=16384*sum(map(len,a)),
                aligned_submitted_bytes=sum(x['row_io']['charged'] for x in steps)),'wrong embedding transfers')
    else:require('embedding_rows' not in r,'resident case used sparse rows')
    return dict(i=i,case=s['case'],group=s['group'],start=s['start'],end=s['end'],scope=sha256_file(d/'scope.json'),
            model=sha256_file(d/'model.json'),clocks=clocks,bytes=total,block_bytes=m['block_bytes_from_open'][-1],
            h2d=sum(v.get('weight_h2d',0) for v in r['traffic'].values()),peak=s['peak'],events=s['events'],
            scores=m['scores'],tokens=tokens,prefixes=[x['prefix'] for x in steps])


def audit(panel):
    from transformers import AutoTokenizer
    plan=read(panel/'plan.json')
    require(plan['source']==SOURCE and plan['prompts']==list(PROMPTS) and plan['cases']==list(map(list,cases())),
            'changed protocol')
    require(sha256_file(WEIGHTS/'receipt.json')==PACKAGE,'wrong tokenizer source')
    receipt=read(WEIGHTS/'receipt.json')
    require(all(sha256_file(WEIGHTS/n)==sha for n,sha in receipt['tokenizer_sha256'].items()),'different tokenizer')
    tok=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False)
    ids=[tok.encode(t,add_special_tokens=True,truncation=False) for t in PROMPTS]
    runs=[trial(panel,i,ids[p]) for i,(p,_,_,_) in enumerate(cases())]
    require(len({r['group'] for r in runs})==len(runs) and all(a['end']<b['start'] for a,b in zip(runs,runs[1:])),
            'overlapping workers or reused cgroup')
    results={}
    for h in (2,4):
        gains={k:[] for k in ('first','last','gap')}
        for p in range(len(PROMPTS)):
            same=[r for r in runs if r['case'][:2]==[p,h]]
            require(len(same)==4 and len({r['scores'] for r in same})==1 and
                    all(r['prefixes']==same[0]['prefixes'] and r['tokens']==same[0]['tokens'] for r in same),
                    'different scores, precision or tokens across arms/repeats')
            for rep in (0,1):
                a,b=sorted((r for r in same if r['case'][2]==rep),key=lambda r:r['case'][3]!='resident')
                for k in gains:
                    ref,obs=a['clocks'][k],b['clocks'][k]
                    gains[k].append(None if ref is None or obs is None else 1-obs/ref)
        results[h]={k:decision(v) for k,v in gains.items()}
    return dict(plan=sha256_file(panel/'plan.json'),prompt_ids=ids,runs=runs,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('panel',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();save(a.out,audit(a.panel))
