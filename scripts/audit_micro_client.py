"""Offline Mistral candidate admission. No latency or external-comparison verdict."""
from argparse import ArgumentParser
import json
from pathlib import Path
from audit_micro_layer_clock import LAYER
from audit_micro_wire import GPU, archive, read, require, verify_admission
from harpq.integrity import sha256_file
from harpq.micro_client import candidate_receipt
from harpq.qsmall import verify_scope


def ledger(path):
    pairs=[s.split() for s in path.read_text().splitlines()]
    pins={k:v for v,k in pairs};require(len(pins)==len(pairs));return pins


def audit(study,ref,mode,lib):
    require(sha256_file(ref/'receipts.sha256')==LAYER)
    gold=ledger(ref/'receipts.sha256');pins=ledger(study/'receipts.sha256')
    seen=set();used=set();prev=0;cases={};gpu=None
    for g in (2,4):
        tag=f'g{g}-client-wiki';old=f'g{g}-physical-wiki';d=study/tag
        def receipt(name):
            k=f'{tag}/{name}.json';used.add(k);return read(d/(name+'.json'),pins[k])
        def reference(name):
            k=f'{old}/{name}.json';return read(ref/k,gold[k])
        a,b=receipt('scope-start'),receipt('scope-end')
        require(verify_scope(a,b,g,prev,seen)=='finished');prev=b['end'];seen.add(b['scope'])
        w,r=receipt('client'),receipt('result');o=reference('result');s=reference('stream')
        require(w['mode']==mode and w['client_library_sha256']==lib and w['request']==s['request']
                and 'error' not in w and w['live_scope'].startswith('0::/')
                and Path(w['live_scope'][3:]).name==a['scope'] and w['live_exe'].startswith('/')
                and w['command'][2]=='scripts/qcompact_device.py'
                and a['begin']<=w['launch']<w['events'][-1][1]<=b['end'])
        if mode=='identity':verify_admission(GPU,r['idle']);require(w['gpu']==GPU)
        else:require(r['idle'] is None)
        require(gpu in (None,w['gpu']));gpu=w['gpu']
        case=candidate_receipt(w,r,g,lib)
        require(case==w['candidate'] and case['tokens']==s['scores']['tokens'] and
                all(r[k]==o[k] for k in ('manifest','package','probe','map','index','pool','static_gpu',
                                           'shared_gpu','gpu_allocator_cap','host_cap','swap_cap')))
        own=r['panels']['own'];other=o['panels']['own']
        # A freshly written archive must match the already authenticated full score
        # and selected-page payload, not just the four reported greedy IDs.
        require(own['archive']==other['archive'])
        logits,_=archive(d/'own.npz',other['archive'],15+len(case['tokens']))
        require(logits[15:].argmax(1).tolist()==case['tokens'])
        for k in ('inputs','predictions','sources','base_history','pages','embedding'):
            require(own['prefill'][k]==other['prefill'][k])
        for x,y in zip(own['steps'],other['steps'],strict=True):
            require(all(x[k]==y[k] for k in ('input','next','base','sources','pages','embedding')))
        cases[tag]=dict(**case,scope=a['scope'],peak_host_bytes=b['peak'],score_archive=other['archive'])
    require(used==set(pins))
    return dict(mode=mode,cases=cases,comparison_eligible=False)


def comparators(study,ref,seal):
    from anchor_private_weights import q4_inventory
    from audit_anchor_admission import LIB,Q4_BIN,SEAL
    from harpq.anchor_mps import check_exchange
    from harpq.anchor_private import check_cold_pages
    from harpq.anchor_wire import score_events
    from harpq.micro_client import WIKI_REQUEST_SHA,q4_request
    meta=read(seal,SEAL)['q4']
    candidates=audit(study,ref,'identity',LIB)
    pins=ledger(study/'q4-receipts.sha256')
    require(set(pins)=={f'q4-{g}/raw.json' for g in (2,4)})
    old=ledger(study/'receipts.sha256')
    prev=read(study/'g4-client-wiki/scope-end.json',old['g4-client-wiki/scope-end.json'])['end']
    groups={v['scope'] for v in candidates['cases'].values()};cases={};tokens=None
    for g in (2,4):
        key=f'q4-{g}/raw.json';r=read(study/key,pins[key]);p=r['phases']
        require((r['arm'],r['mode'],r['gib'],r['horizon'],r['panel'],r['gpu'],r['rc'])==
                ('q4','identity',g,4,WIKI_REQUEST_SHA,GPU,0) and 'error' not in r
                and r['client_cap_mib'] is None and r['comparison_eligible'] is False
                and r['client_lib']==LIB and r['executable']==Q4_BIN
                and r['command'][2:]==['14','16','0','--wire-own']
                and r['live_exe']==r['command'][0] and r['live_scope'].startswith('0::/')
                and Path(r['live_scope'][3:]).name==r['cgroup'] and r['cgroup'] not in groups
                and r['limit']==g<<30 and r['swap']==0 and r['peak']>0
                and p[0]['label']=='before-cold' and p[-1]['label']=='exit'
                and prev<=p[0]['at']<=r['launch']<=r['events'][-1][1]<=p[-1]['at'])
        events=dict(line.split() for line in r['memory_events'].splitlines())
        require(events['oom']==events['oom_kill']=='0' and r['cold']['seal']==SEAL and
                sha256_file(study/f'q4-{g}/stderr')==r['stderr'])
        verify_admission(GPU,r['pre'])
        check_exchange('identity',r['hello'],r['reply'],r['pid'],r['peer'],GPU)
        check_cold_pages(q4_inventory(),meta,r['cold'])
        scores=score_events(r['launch'],r['events'],q4_request(r['request']),'own')
        require(scores==r['scores'] and (tokens is None or scores['tokens']==tokens))
        tokens=scores['tokens'];prev=p[-1]['at'];groups.add(r['cgroup'])
        cases[str(g)]=dict(pid=r['pid'],host_peak=r['peak'],tokens=tokens,client_cap_mib=None)
    return dict(**candidates,q4_own=cases)


def cold_cases(study,fixture,seal):
    from harpq.anchor_private import check_cold_pages
    from harpq.micro_cold import PAYLOAD,candidate_files,load_sealed,visible_files
    expected=candidate_files(fixture);meta=load_sealed(fixture/'seal.json',seal)
    pins=ledger(study/'receipts.sha256');cases={}
    for g in (2,4):
        tag=f'g{g}-client-wiki'
        def receipt(name):
            key=f'{tag}/{name}.json';return read(study/key,pins[key])
        w=receipt('client');start=receipt('scope-start');c=w['command']
        v=visible_files(expected,*map(Path,c[3:7]),Path(c[11]),Path(c[c.index('--row-index')+1]))
        data=w['cold'];check_cold_pages(expected,meta,data)
        require((data['arm'],data['seal'],data['payload'],data['aliases'])==
                ('eight-page',seal,PAYLOAD,sum(map(len,v.values()))) and
                start['begin']<=w['cold_observed_ns']<=w['launch'])
        cases[str(g)]={k:data[k] for k in ('files','bytes','pages','before','aliases','page_size')}
        cases[str(g)]['resident_after']=sum(n for _,n in data['after'].values())
    return cases


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('reference',type=Path)
    p.add_argument('mode',choices=('identity','cap'));p.add_argument('lib_sha')
    p.add_argument('--q4-seal',type=Path)
    p.add_argument('--cold-fixture',type=Path);p.add_argument('--cold-seal')
    a=p.parse_args()
    if a.q4_seal:
        from audit_anchor_admission import LIB
        require((a.mode,a.lib_sha)==('identity',LIB))
        report=comparators(a.study,a.reference,a.q4_seal)
    else:report=audit(a.study,a.reference,a.mode,a.lib_sha)
    if (a.cold_fixture is None)!=(a.cold_seal is None):raise ValueError('incomplete private fixture identity')
    if a.cold_fixture is not None:report['harp_cold']=cold_cases(a.study,a.cold_fixture,a.cold_seal)
    print(json.dumps(report,sort_keys=True))
