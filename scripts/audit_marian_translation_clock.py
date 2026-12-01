"""Replay the four isolated ME1 clocks; reference labels are never used by a timed worker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from audit_marian_bands import GPU, read, require
from audit_marian_wmt_teacher import PANEL
from harpq.integrity import sha256_file
from harpq.marian_full_stream import ME1, WMT_VIEW
from harpq.marian_translation_clock import check_visit, endpoints, schedule
from harpq.mixtral_wsl import verify_admission

QUALIFIED='321e46c32f45578a4f89801325371f8e2a44bdcbea0812c773abf7c22a8af074'
DOCS='bc361f92a131d2bd974d252cae05870174f8383d1a4a584b8ca3630d8b7e535a'


def roster(panel):
    rows=read(panel,PANEL)['rows']
    compact=json.dumps([[x['id'],x['doc']] for x in rows],separators=(',',':'))
    require(sha256(compact.encode()).hexdigest()==DOCS,'wrong document roster')
    return compact


def audit(study,qualified,pin):
    q=read(qualified/'verified.json',QUALIFIED);view=read(qualified/'free.json',WMT_VIEW)['rows']
    meta=read(qualified/'meta.json',q['meta'])
    ids,docs=zip(*read(study/'documents.json',DOCS),strict=True)
    require(list(ids)==[r['id'] for r in view] and len(docs)==256 and len(set(docs))==170
            and q['advance'] and q['exact'],'unqualified clock panel')
    ledger=study/'periods.sha256';require(sha256_file(ledger)==pin,'wrong period ledger')
    pins=[line.split() for line in ledger.read_text().splitlines()]
    require([name for _,name in pins]==[f'p{i}.json' for i in range(4)] and
            len({h for h,_ in pins})==4,'reused or missing worker')
    base={m:read(qualified/(m+'.json'),a['pin']) for m,a in q['arms'].items()}
    obs={m:[] for m in base};summary=[];scopes=set();boot=None;prev_end=0
    for i,(h,name) in enumerate(pins):
        w=read(study/name,h);mode,order=schedule(i,len(ids));verify_admission(GPU,w['idle'])
        require((w['mode'],w['period'],w['gpu'],w['view'],w['meta'],w['me1'],w['vocab'],w['torch'],w['cuda'])==
                (mode,i,GPU,WMT_VIEW,q['meta'],ME1,meta['vocab'],q['torch'],q['cuda']),'wrong process identity')
        require(w['cap']==4<<30 and w['swap']==0 and 0<w['host_peak']<=w['cap'] and
                0<w['peak']<=w['reserved'] and w['scope'].startswith('run-') and w['scope'] not in scopes
                and (boot is None or w['boot']==boot) and prev_end<=w['start']<w['ready']<w['end'],
                'invalid budget, setup window or overlapping processes')
        scopes.add(w['scope']);boot=w['boot'];prev_end=w['end'];last=w['ready']
        canonical=[None]*len(ids);traffic=[0]*5;calls=0;kept=0;warm_calls=0
        for j,(idx,r) in enumerate(zip(order,w['rows'],strict=True)):
            ref=base[mode];gold=ref['rows'][idx];flow=ref['flows'][idx]
            sample=check_visit(r,gold,flow,ids[idx],last,w['end']);last=r['emissions'][-1]
            calls+=6*len(r['ids'])
            if j<2:
                warm_calls+=6*len(r['ids'])
                continue
            canonical[idx]=sample;kept+=len(r['ids'])
            for t,num in enumerate([sum(x[1] for x in r['blocks']),sum(x[2] for x in r['blocks']),
                                    *r['file_h2d'],r['guest']]):traffic[t]+=num
        require(all(x is not None for x in canonical) and calls==w['unpack_calls'] and
                kept==q['generated'] and calls-warm_calls==q['decoder_calls'] and
                traffic[:4]==q['arms'][mode]['encoder_file_h2d']+q['arms'][mode]['decoder_file_h2d'],
                'incomplete endpoints, fused launches or measured byte bill')
        obs[mode].append(canonical)
        summary.append(dict(mode=mode,period=i,setup_ms=(w['ready']-w['start'])/1e6,
                            gpu_peak=w['peak'],gpu_reserved=w['reserved'],host_peak=w['host_peak'],
                            encoder_file_h2d=traffic[:2],decoder_file_h2d=traffic[2:4],guest_file=traffic[4]))
    return dict(qualified=QUALIFIED,periods_sha=pin,workers=summary,sentences=len(ids),documents=len(set(docs)),
                steps_per_period=q['generated'],continuations_per_period=q['generated']-len(ids),
                warmups_per_worker=2,metrics=endpoints(obs['resident'],obs['stream'],docs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    r=s.add_parser('roster');r.add_argument('panel',type=Path)
    a=s.add_parser('audit');a.add_argument('study',type=Path);a.add_argument('qualified',type=Path);a.add_argument('pin')
    args=p.parse_args()
    if args.action=='roster':sys.stdout.write(roster(args.panel))
    else:print(json.dumps(audit(args.study,args.qualified,args.pin),sort_keys=True,allow_nan=False))
