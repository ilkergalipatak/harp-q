"""CPU replay of the four full-model allocator controls, including genuine rejection."""
import argparse
import json
from pathlib import Path

from audit_marian_bands import GPU, read, require
from audit_marian_translation_clock import QUALIFIED
from harpq.integrity import sha256_file
from harpq.marian_capacity import cap_schedule, capacity_claim, fingerprint, validate_admission
from harpq.marian_full_stream import ME1, WMT_VIEW
from harpq.mixtral_wsl import verify_admission


def audit(study,qualified,pin):
    q=read(qualified/'verified.json',QUALIFIED);meta=read(qualified/'meta.json',q['meta'])
    inputs=read(qualified/'free.json',WMT_VIEW)['rows']
    ledger=study/'periods.sha256';require(sha256_file(ledger)==pin,'wrong period ledger')
    pins=[s.split() for s in ledger.read_text().splitlines()]
    require([name for h,name in pins]==[f'p{i}.json' for i in range(4)] and len(set(h for h,_ in pins))==4,
            'missing or reused worker')
    cells=[];done=[];scopes=set();boot=None;end=0
    for i,(h,name) in enumerate(pins):
        mode,mib=cap_schedule(i);w=read(study/name,h);proof=w['proof'];verify_admission(GPU,w['idle'])
        require((w['mode'],w['period'],w['view'],w['me1'],w['meta'],w['gpu'],w['torch'],w['cuda'])==
                (mode,i,WMT_VIEW,ME1,q['meta'],GPU,q['torch'],q['cuda']) and w['cap']==4<<30 and w['swap']==0
                and 0<w['host_peak']<=w['cap'] and w['scope'].startswith('run-') and w['scope'] not in scopes
                and (boot is None or boot==w['boot']) and end<=w['begin']<w['end'],'wrong runtime identity/budget')
        scopes.add(w['scope']);boot=w['boot'];end=w['end']
        n=len(w['rows']);validate_admission(proof,mib<<20,n,len(inputs))
        require(w['vocab']==(None if proof['at']=='setup' else meta['vocab']),'wrong tied vocabulary')
        parent=read(qualified/(mode+'.json'),q['arms'][mode]['pin']);totals=[0]*4;steps=0
        for j,r in enumerate(w['rows']):
            ref=parent['rows'][j];expected=parent['flows'][j];flow=r['flow'];steps+=len(ref['ids'])
            require(r['id']==inputs[j]['id'] and r['sha']==fingerprint(ref) and r['file_h2d']==ref['file_h2d']
                    and all(flow[k]==expected[k] for k in ('encode','decode','arena_after')) and
                    flow['guest_encode']>=sum(t[1] for t in flow['encode']) and flow['guest_decode']>=r['file_h2d'][0],
                    'incomplete or changed source, score or transfer')
            for k,b in enumerate([sum(t[1] for t in flow['encode']),sum(t[2] for t in flow['encode']),*r['file_h2d']]):
                totals[k]+=b
        complete=n==len(inputs);done.append(complete)
        if complete:require(steps==q['generated'] and totals==q['arms'][mode]['encoder_file_h2d']+
                            q['arms'][mode]['decoder_file_h2d'],'incomplete full panel')
        cells.append(dict(mode=mode,mib=mib,completed_sources=n,verified_steps=steps,at=proof['at'],
                          error=proof['error'],ooms=proof['run_ooms'],peak=proof['peak'],reserved=proof['reserved'],
                          host_peak=w['host_peak'],completed_file_h2d=totals))
    return dict(qualified=QUALIFIED,periods_sha=pin,capacity_advantage=capacity_claim(done),cells=cells)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path)
    p.add_argument('qualified',type=Path);p.add_argument('pin')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
