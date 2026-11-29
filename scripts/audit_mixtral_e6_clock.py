"""Recompute latency and decode-only direct bytes from every paired clock record, on CPU."""
import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np

from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_e6_clock import ORDER,paired
from harpq.mixtral_e6_budget import SLOT,placement
from harpq.mixtral_e6_replica import FRESH_SEAL,expected_reads,paired_p95

BUDGET='ffc48fa2dbbb81aec3e39863aa745028689ca554f56c5c7a0af066c6c04740f2'
CLOCK='5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c'


def check(value,message):
    if not value: raise ValueError(message)


def audit(root,reference,*,replica_panel=None):
    prior=json.loads(bound_bytes(reference/'result.json',BUDGET,1<<20))
    report=json.loads((root/'result.json').read_bytes()); paths=report['files']
    panel=prior['panel']; ids=None; numerical={}; counters={}
    if replica_panel is not None:
        panel=FRESH_SEAL
        seal=json.loads(bound_bytes(replica_panel/'seal.json',panel,65536))
        ids=np.load(BytesIO(bound_bytes(replica_panel/'ids.npy',seal['ids'],65536)),allow_pickle=False)
        check(ids.shape==(24,38) and ids.dtype==np.int64,'invalid sealed input')
    check(report['gpu']==prior['gpu'] and report['library']==CLOCK and report['prior']==BUDGET and
          report['panel']==panel and prior['plan']['donor']==3,'wrong identity')
    names=[f'{rep}-{arm}-{mode}.json' for rep,order in enumerate(ORDER) for arm,mode in order]
    check([f for f,h in paths]==names,'incomplete or unbalanced clocks')
    values={}; token_reference=None
    for name,digest in paths:
        rep,arm,mode=name[:-5].split('-')
        data=json.loads(bound_bytes(root/name,digest,1<<20)); rows=data['rows']
        case=prior['arms'][arm][mode]
        check(data['opened']=={k:n*SLOT for k,n in placement(3,mode=='swap').items()},'unmatched budget')
        check([(r['window'],r['pos']) for r in rows]==[(w,p) for w in range(24) for p in (0,*range(6,38))],
              'unpaired positions')
        decode=[r for r in rows if r['pos']]
        check(all(type(r['ns'])==int and r['ns']>0 and type(r['read'])==int and r['read']>=0 and
                  r['read']%4096==0 for r in rows),'bad clock or read')
        if ids is None:
            check(all(data[k]==case[k] for k in ('inputs','logits','counts')),'unmatched compute or counts')
            paired_rows=json.loads(bound_bytes(reference/f'{arm}-{mode}.json',case['rows'],1<<20))
            check(all((r['window'],r['pos'],r['route'])==(q['window'],q['pos'],q['live']) for r,q in
                      zip(decode,paired_rows,strict=True)),'changed decode route')
        else:
            routes=[r['q0'] for r in rows]
            check(all(r['token']==ids[r['window'],r['pos']] and len(r['q0'])==(1 if r['pos'] else 6)
                      and len(set(r['route']))==len(r['route'])==2 and
                      all(type(i)==int and 0<=i<8 for i in r['route']) for r in rows),'wrong input or route')
            check(expected_reads(routes,mode)==[r['read'] for r in rows],'wrong read increments')
            sig=(data['inputs'],data['logits'],routes,[r['route'] for r in rows])
            check(sig==numerical.setdefault(arm,sig),'placement/repeat changed inputs, logits or routing')
            check(data['counts']==counters.setdefault((arm,mode),data['counts']),'counts changed on repeat')
        tokens=[r['token'] for r in rows]
        if token_reference is None: token_reference=tokens
        check(tokens==token_reference,'changed input IDs between layouts')
        total=sum(x['ssd_physical'] for x in data['counts'].values())
        check(total==sum(r['read'] for r in rows),'read delta did not telescope')
        values[int(rep),arm,mode]=dict(ns=[r['ns'] for r in decode],read=[r['read'] for r in decode],total=total)
    result={}
    for arm in ('trace33','trace32'):
        times={}; reads={}; io={}
        for mode in ('fixed','swap'):
            two=[values[i,arm,mode] for i in range(2)]
            check(two[0]['read']==two[1]['read'] and two[0]['total']==two[1]['total'],'nondeterministic reads')
            times[mode]=np.array([v['ns'] for v in two]).reshape(2,24,32)
            reads[mode]=np.array(two[0]['read'])
            d=int(reads[mode].sum()); io[mode]=dict(decode=d,prefill=two[0]['total']-d,total=two[0]['total'])
        res=paired(times['fixed'],times['swap'])
        if ids is not None:
            res['tail']=paired_p95(times['fixed'],times['swap'])
            res['all_three_lower']=bool(io['swap']['decode']<io['fixed']['decode'] and
                                         res['faster'] and res['tail']['lower'])
        group={}
        delta=reads['swap']-reads['fixed']
        for label,mask in [('less',delta<0),('same',delta==0),('more',delta>0)]:
            group[label]=dict(positions=int(mask.sum()))
            if mask.any():
                group[label]['mean_delta_ms']=float((times['swap']-times['fixed']).reshape(2,768)[:,mask].mean()/1e6)
        result[arm]=dict(**res,bytes=io,read_change_groups=group)
    return dict(run=sha256_file(root/'result.json'),arms=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path); p.add_argument('reference',type=Path)
    p.add_argument('--replica-panel',type=Path)
    a=p.parse_args(); print(json.dumps(audit(a.run,a.reference,replica_panel=a.replica_panel),
                                       sort_keys=True,separators=(',',':'),allow_nan=False))
