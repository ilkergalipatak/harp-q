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


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('reference',type=Path)
    p.add_argument('mode',choices=('identity','cap'));p.add_argument('lib_sha')
    a=p.parse_args();print(json.dumps(audit(a.study,a.reference,a.mode,a.lib_sha),sort_keys=True))
