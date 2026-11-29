"""Offline rescore sealed route rows; on the original filesystem also audit submitted extents."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from harpq.checkpoint_block import ATTN, expert_names
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_e6_holdout import DECODE, LENGTH, PREFILL, WINDOWS
from harpq.mixtral_e6_residual import trace_lanes

ARMS=('trace33','trace32')
MODES=('base','fixed','fit')
PRIOR='446eb5d019e04d1db086a6b0c056f8e55677e364396c452fb509e727e41b633c'
PINS='c50a9af302c6fa9b711994d0b84431b67f1275d8dbf2fe92e07144a04c39e010'


def check(condition,msg):
    if not condition: raise ValueError(msg)


def quality(a,report):
    old=json.loads(bound_bytes(a.prior/'result.json',PRIOR,65536))
    check(report['prior']==PRIOR and report['pins']==PINS and
          all(report[k]==old[k] for k in ('gpu','panel')),'wrong experiment identity')
    draws=np.random.default_rng(620292).integers(WINDOWS,size=(10000,WINDOWS))
    audited={}
    for arm in ARMS:
        prev=json.loads(bound_bytes(a.prior/(arm+'.json'),old['rows'][arm],1<<20))
        results=report['arms'][arm]
        check(len({m['inputs'] for m in results.values()})==1 and
              all(results['fixed'][k]==results['fit'][k] for k in ('logits','rows')),'cache/control drift')
        for mode in MODES:
            rows=json.loads(bound_bytes(a.run/f'{arm}-{mode}.json',results[mode]['rows'],1<<20))
            check(len(rows)==len(prev)==WINDOWS*DECODE,'panel size')
            for i,(x,p) in enumerate(zip(rows,prev,strict=True)):
                check(x['window']==p['window']==i//DECODE and x['pos']==p['pos']==PREFILL+i%DECODE,
                      'panel coordinates')
                check((mode!='base' or x['live']==p['q1']) and
                      ((mode!='base' and 6 in p['q0']) or x['matched']==p['q1']),'control mismatch')
                for k in ('matched','live'):
                    pair=x[k]
                    check(len(pair)==len(set(pair))==2 and all(type(e)==int and 0<=e<8 for e in pair),
                          'invalid route')
            def correct(routes):
                return np.array([set(p['bf1'])==set(s) for p,s in zip(prev,routes,strict=True)])
            base=correct(r['q1'] for r in prev); teacher=correct(r['patched'] for r in prev)
            for variant in ('live','matched'):
                after=correct(r[variant] for r in rows)
                fixed=int((~base & after).sum()); broken=int((base & ~after).sum())
                target=int(teacher.sum()-base.sum())
                score=dict(n=len(rows),wrong=int((~base).sum()),correct_after=int(after.sum()),fixed=fixed,
                           broken=broken,net=fixed-broken,oracle_net=target,oracle_fixed=int((~base & teacher).sum()),
                           oracle_fixes_kept=int((~base & teacher & after).sum()),net_retained=(fixed-broken)/target)
                check(score==results[mode]['scores'][variant],'independent route recount failed')
                if mode=='fixed':
                    diff=(after.astype(int)-base).reshape(WINDOWS,DECODE).sum(1)
                    ci=np.quantile(diff[draws].sum(1)*100/len(rows),[.025,.975]).tolist()
                    audited.setdefault(arm,{})[variant]=dict(**score,net_pp_ci=ci)
    return audited


def traffic(a,report):
    from audit_mixtral_traffic import inventory
    pins=json.loads(bound_bytes(a.packs/'pins.json',PINS,65536))
    inverse={}; sizes={}
    for layer,path in enumerate((a.base_package,a.packs/'1')):
        receipt=json.loads(bound_bytes(path/'receipt.json',pins[layer]['receipt'],65536))
        _,packets=inventory(path,receipt)
        for (n,s,c),ext in packets.items():
            check(ext not in inverse,'ambiguous packet extent')
            key=(layer,n,s,c); inverse[ext]=key; sizes[key]=ext[-1]
    with a.trace.open() as lines:
        lanes=trace_lanes(lines,inverse,[(arm,mode) for arm in ARMS for mode in MODES])
    result={}
    for arm in ARMS:
        ordinary=None; evidence={}
        for mode in MODES:
            reads=lanes[arm,mode]
            e6=Counter(); unique=Counter(); repeats=Counter(); non_e6=Counter(); by_owner=Counter()
            for key,times in reads.items():
                l,n,s,c=key
                is_e6=(l==0 and n in expert_names(6))
                allowed=3 if n in ATTN[2:] or (is_e6 and mode!='base') else 2
                check(s<allowed and (l==0 or n in ATTN),'forbidden read')
                count=sizes[key]*times
                by_owner['attention'+str(l) if n in ATTN else 'experts0']+=count
                if is_e6:
                    e6[s]+=count; unique[s]+=1; repeats[s]+=times
                else: non_e6[key]=times
            expected={name:cc['ssd_physical'] for name,cc in report['arms'][arm][mode]['counts'].items()}
            check(by_owner==expected,'direct IO bytes differ from runtime')
            if ordinary is None: ordinary=non_e6
            check(ordinary==non_e6,'non-E6 packet traffic changed')
            expected_depth=2 if mode=='base' else 3
            check(unique=={s:288 for s in range(expected_depth)},'incomplete expert-stage coverage')
            if mode in ('base','fit'): check(unique==repeats,'unexpected stage reread with sufficient cache')
            evidence[mode]=dict(total=sum(by_owner.values()),e6_by_stage=dict(e6),
                                submits=dict(repeats),unique=dict(unique))
        for v in evidence.values(): v['extra']=v['total']-evidence['base']['total']
        result[arm]=evidence
    return dict(trace_sha256=sha256_file(a.trace),arms=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('run','prior','trace','packs','base-package'):
        p.add_argument('--'+n,type=Path,required=n in ('run','prior'))
    a=p.parse_args()
    report=json.loads((a.run/'result.json').read_text())
    out=dict(run=sha256_file(a.run/'result.json'),quality=quality(a,report))
    if a.trace:
        check(a.packs and a.base_package,'packet inventory required')
        out['traffic']=traffic(a,report)
    print(json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False))
