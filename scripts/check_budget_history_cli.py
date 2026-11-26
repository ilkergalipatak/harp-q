"""Functional oracle for four fresh public CLI processes. No latency inference."""
import argparse
import json
from pathlib import Path
from harpq.history_lookup import replay_lookup
from harpq.integrity import sha256_file
from harpq.repaired_envelope import DEMAND_TABLE

PROMPT_IDS=[1,624,989,1712,28725,624,989,1712,28725,624,989]


def observed(events,limit=8):
    if not events or events[-1].get('event')!='done' or events[-1].get('request')!=0:
        raise ValueError('missing single-request completion')
    row=events[-1]['result'];ids=row['token_ids']
    if (not 1<=len(ids)<=limit or any(type(t) is not int or not 0<=t<32000 for t in ids)
            or 2 in ids[:-1] or (len(ids)<limit and ids[-1]!=2) or
            events[:-1]!=[dict(request=0,event='token',position=i,id=t) for i,t in enumerate(ids,1)]):
        raise ValueError('live events differ from completed response')
    return row


def panel(root):
    report={}
    for ram in (256,1280):
        data={};files={};plan=None
        for lane in ('serial','verify'):
            f=root/f'{ram}-{lane}.jsonl';files[lane]=sha256_file(f)
            v=observed([json.loads(line) for line in f.read_text().splitlines()]);t=v['token_ids']
            if lane=='serial':plan=replay_lookup(PROMPT_IDS,t,limit=8)
            if (len(t)!=8 or v['model']!='mistral-repaired' or v['opening']!='demand' or
                    v['trusted_demand_sha256']!=DEMAND_TABLE or v['direct_source']!='extent' or
                    v['cache_mib']!=[256,ram] or v['ram_layout']!='compact' or v['eligible_prefixes']!=[2,3] or
                    v['aligned_read_budget_bytes']!=4<<30 or v['prompt_tokens']!=len(PROMPT_IDS)
                    or v['prompt_groups']!=[8,3]):raise ValueError('wrong CLI workload')
            groups=plan['groups'];widths=[1]*(len(t)-1) if lane=='serial' else [1+len(g['proposed']) for g in groups]
            steps=v['read_steps'];warm=2 if ram==256 else 3
            for j,(w,s) in enumerate(zip([8,3,*widths],steps,strict=True)):
                p=2 if j==0 else warm;quotes=s['quotes']
                if (s['prefix']!=p or s['columns']!=w or s['phase']!=('prompt' if j<2 else 'decode') or
                        s['members']!=[0] or s['fallback_projections']!=0 or s['charged']!=s['completed'] or
                        s['completed']!=quotes[p-1] or not s['completed']<=4<<30 or
                        (p==2 and quotes[2]<=4<<30)):raise ValueError('incorrect per-forward weight admission')
            for k in ('prompt','decode'):
                if v['traffic'][k]['ssd_physical']!=sum(s['completed'] for s in steps if s['phase']==k):
                    raise ValueError('traffic/guard ledger mismatch')
            if lane=='verify':
                st=v['history_verify']
                if (st['decode_passes'],st['proposed'],st['accepted'])!=(len(groups),plan['proposed'],plan['accepted']):
                    raise ValueError('different causal draft outcomes')
            elif 'history_verify' in v:raise ValueError('invalid serial control')
            data[lane]=v
        a,b=(data[k] for k in ('serial','verify'))
        if (a['token_ids']!=b['token_ids'] or a['continuation']!=b['continuation'] or
                a['traffic']['prompt']!=b['traffic']['prompt'] or a['read_steps'][:2]!=b['read_steps'][:2]
                or not plan['accepted']):raise ValueError('no matched positive control')
        for key in ('ssd_physical','weight_h2d'):
            if a['traffic']['decode'][key]*len(groups)!=b['traffic']['decode'][key]*7:
                raise ValueError('unexpected bytes for committed passes')
        report[ram]=dict(tokens=b['token_ids'],text=b['continuation'],files=files,
                         prefixes=[s['prefix'] for s in b['read_steps']],history=b['history_verify'],
                         traffic={k:v['traffic'] for k,v in data.items()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    a=p.parse_args();r=panel(a.root)
    with (a.root/'audit.json').open('x') as f:json.dump(r,f,sort_keys=True,allow_nan=False)
