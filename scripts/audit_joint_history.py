"""Reconstruct committed and trial input rows from live token IDs; check all three traffic sources."""
import argparse
import json
from pathlib import Path

from budget_scope import save
from check_budget_history_cli import PROMPT_IDS as REPEAT, observed
from embedding_row_pilot import require
from harpq.direct_embedding import row_spans
from harpq.embedding_rows import MISTRAL_INDEX, _HEADER
from harpq.history_lookup import bounded_draft
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS
from harpq.repaired_envelope import DEMAND_TABLE, PACKAGE
from joint_history_trial import CASES, CONTROL
from mlp_stream_pilot import CAP, HEAD, bound, read
from second_ram_study import identity

TRAFFIC='6b48ab0ff5e0980653dd7313148c3c9ca842375f6f2395b7b55be0ba08619ebd'
PROMPTS={'repeat':REPEAT,'plain':list(PROMPT_IDS)}


def inputs_for(prompt,tokens,limit,verify,*,start_stable):
    """Replay with committed history only. Reference IDs grade guesses, never form guesses."""
    i=1;groups=[];proposed=accepted=0
    while i<len(tokens):
        draft=bounded_draft(prompt+tokens[:i],limit-i) if verify and (groups or start_stable) else []
        groups.append([tokens[i-1],*draft]);proposed+=len(draft)
        matched=0
        for guess,actual in zip(draft,tokens[i:]):
            if guess!=actual:break
            matched+=1
        accepted+=matched;i+=min(matched+1,len(tokens)-i)
    stats=dict(decode_passes=len(groups),proposed=proposed,accepted=accepted)
    if verify and groups and tokens[-1]==2 and matched and i==len(tokens) and draft[matched-1]==2:
        stats['accepted_eos']=True
    return groups,stats


def audit(root,out,index,natural=None):
    from joint_history_inputs import frozen
    cases,prompts=frozen(natural) if natural else (CASES,PROMPTS)
    traffic=read(bound(root/'isolated/audit.json',TRAFFIC))
    prior=read(bound(root/'text/audit.json',CONTROL));_,build=identity(root)
    _,vocab,cols,offset,_=_HEADER.unpack_from(bound(index,MISTRAL_INDEX).read_bytes())
    require((vocab,cols)==(32000,4096) and build==traffic['build']==prior['build'],'source geometry/build differs')
    report={};groups=set()
    for h in ((2,) if natural else (2,4)):
        receipt=traffic['hosts'][str(h)]['cases'][1]
        control=read(bound(root/'isolated'/f'h{h}-1-second/run.json',receipt['report']))['steps']
        for case,(_,limit) in cases.items():
            prompt=prompts[case];pair={}
            for lane in ('serial','verify'):
                d=out/f'h{h}-{case}-{lane}';r=read(d/'text.json')
                rows=bound(d/'events.jsonl',r['events']).read_text().splitlines()
                v=observed([json.loads(l) for l in rows],limit);tokens=v['token_ids'];clock=r['clock_ns']
                require(r['tokens']==tokens and r['host']==h and r['group'] not in groups and r['pages']>0
                    and r['library']==build['binary'] and r['package']==PACKAGE and r['second_ram']
                    and r['probe']==[0,2,0] and 0<r['peak']<=h<<30 and not r['oom']
                    and len(clock)==1+len(tokens) and 0<clock[0] and all(b>a for a,b in zip(clock,clock[1:]))
                    and v['model']=='mistral-repaired' and v['trusted_demand_sha256']==DEMAND_TABLE
                    and v['ram_layout']=='compact' and v['second_stage_ram'] and v['direct_source']=='extent'
                    and v['eligible_prefixes']==[2,3] and v['cache_mib']==[1152,256 if h==2 else 1280]
                    and v['precision_policy']=='redistribute_mlp_w6' and v['aligned_read_budget_bytes']==CAP
                    and v['prompt_tokens']==len(prompt),'unverified input, output, cache or process boundary')
                groups.add(r['group'])
                pre=[prompt[i:i+8] for i in range(0,len(prompt),8)]
                dec,stats=inputs_for(prompt,tokens,limit,lane=='verify',start_stable=len(pre)>1)
                require(v.get('history_verify')==(stats if lane=='verify' else None)
                    and v['prompt_groups']==list(map(len,pre)),'incorrect commit/proposal count')
                steps=v['read_steps'];used={'prompt':[],'decode':[]}
                for i,(ids,s) in enumerate(zip(pre+dec,steps,strict=True)):
                    anchor=control[min(i,1)];base=anchor['ledger'];phase='prompt' if i<len(pre) else 'decode'
                    spans=row_spans(ids,offset,4*cols);cost=sum(b-a for a,b in spans)
                    returned=sum(min(b,offset+vocab*4*cols)-a for a,b in spans)
                    require(s['columns']==len(ids) and s['phase']==phase and s['members']==[0]
                        and all(s.get(k)==base.get(k) for k in ('quotes','prefix','policy','ordinary_packet_quote','completed'))
                        and s['charged']==s['completed'] and not s['fallback_projections']
                        and s['row_io']==dict(quoted=cost,charged=cost,returned=returned) and s['head_io']==base['head_io']
                        and s['combined_quotes']==[q+cost+HEAD for q in s['quotes']]
                        and s['combined_charged']==s['charged']+cost+HEAD<=CAP,'wrong physical charge or route')
                    if phase=='decode' and len(ids)>1:
                        q=s['quotes']
                        require(all(next((p for p in (3,2) if q[p-1]+HEAD+j<=CAP),0)==(3 if h==4 else 2)
                                    for j in range(0,81921,4096)),'precision changes within possible group')
                    used[phase].append((s,anchor['counts']))
                for phase,pieces in used.items():
                    c=v['traffic'][phase]
                    require(all(c[k]==sum(ref[k] for _,ref in pieces) for k in
                        ('weight_h2d','ssd_physical','requests','ram_hits','gpu_hits')),'actual projection traffic differs')
                for label,width in [('embedding_rows',4*cols),('output_head',HEAD)]:
                    total=sum(len(x) for x in pre+dec) if label=='embedding_rows' else len(steps)
                    require(v[label]['h2d_bytes']==width*total and
                        v[label]['aligned_submitted_bytes']==sum(s['row_io' if label=='embedding_rows' else 'head_io']['charged']
                                                                 for s in steps),'actual row/head traffic differs')
                pieces=used['decode']
                pair[lane]=dict(tokens=tokens,continuation=v['continuation'],events=r['events'],report=sha256_file(d/'text.json'),
                    peak=r['peak'],decode_cols=list(map(len,dec)),**stats,first_ns=clock[0],last_ns=clock[-2],
                    decode_aligned=sum(s['combined_charged'] for s,_ in pieces),
                    decode_h2d=v['traffic']['decode']['weight_h2d']+len(pieces)*HEAD+sum(map(len,dec))*4*cols)
            require(pair['serial']['tokens']==pair['verify']['tokens']
                and (case!='plain' or pair['serial']['tokens']==prior['hosts'][str(h)]['tokens']),'greedy mismatch')
            report[f'h{h}-{case}']=pair
    result=dict(build=build,prior=CONTROL,traffic=TRAFFIC,cases=report)
    if natural:
        sums={lane:sum(p[lane]['decode_aligned'] for p in report.values()) for lane in ('serial','verify')}
        require(sums['serial']>0,'empty natural decode comparison')
        result.update(natural=natural[1],decode_aligned=sums,follow_up=10*sums['verify']<=9*sums['serial'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out','index','new_report'):p.add_argument(k,type=Path)
    p.add_argument('--natural',nargs=2,metavar=('MANIFEST','SHA256'))
    a=p.parse_args();save(a.new_report,audit(a.root,a.out,a.index,a.natural))
