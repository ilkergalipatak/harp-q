"""Compare natural rolling gates and cross the two rankers only at the registered sites."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from audit_micro_selector import crossed
from audit_micro_teacher import archive,ledger,read,require,verify_scope
from audit_micro_wire import GPU,MAP,MANIFEST,FIT,check_policy,verify_admission
from harpq.anchor_wire import score_events
from harpq.lazy_experts import bound_bytes
from harpq.selector_witness import band_pair,contrast,describe,selected_sites

ORDERED='fb79eb15d0cc5d2591cf1a798aa5e77d08bb7835e54be3a352a7bf48a37c5db9'


def audit(study,original,pin,gpu=False):
    old=read(original/'ordered/verified.json',ORDERED)
    require(not old['passed'] and old['systems_replication']=={'wiki':1,'play':2}
            and old['physical_exact']=={'wiki':True,'play':True})
    prior=ledger(original/'receipts.sha256',old['ledger']);new=ledger(study/'receipts.sha256',pin)
    roles=(('dense','g4-oracle-play',4),('physical','g2-physical-play',2))
    keys=('scope-start','scope-end','result','stream')
    require(set(new)=={f'{tag}/{k}.json' for _,tag,_ in roles for k in keys})
    sites=selected_sites('free-play',31);summaries={};inputs={};receipts={};seen=set();prev=0
    for role,tag,cap in roles:
        d=study/tag
        a,b,r,w=[read(d/(k+'.json'),new[tag+'/'+k+'.json']) for k in keys]
        ref=read(original/tag/'result.json',prior[tag+'/result.json'])
        oldwire=read(original/tag/'stream.json',prior[tag+'/stream.json'])
        require(verify_scope(a,b,cap,prev,seen)=='finished' and b['peak']<=cap<<30)
        seen.add(b['scope']);prev=b['end'];verify_admission(GPU,r['idle'])
        require((r['gpu'],r['map'],r['manifest'],r['probe'])==(GPU,MAP,MANIFEST,FIT)
                and w['request']==oldwire['request'] and w['rc']==0
                and a['begin']<=w['launch']<w['events'][-1][1]<=b['end'])
        stream=score_events(w['launch'],w['events'],w['request'],'own')
        require(w['scores']==stream and stream['tokens']==old['periods'][tag]['tokens']
                and stream['stop']==old['periods'][tag]['stop']=='horizon')
        if role=='dense':
            require(all(r[k]==ref[k] for k in ('inputs','emitted','rolling_calls')))
            capture,baseline=r,ref
        else:
            check_policy(r)
            require(all(r[k]==ref[k] for k in ('kernel','index','package','pool','static_gpu','shared_gpu',
                'leaf_queue_kernel','gpu_allocator_cap','host_cap','swap_cap','threads'))
                and r['host_admission']['scope']==b['scope'] and r['host_peak']<=b['peak'])
            capture,baseline=(v['panels']['own'] for v in (r,ref))
            for u,v in zip([capture['prefill'],*capture['steps']],[baseline['prefill'],*baseline['steps']],strict=True):
                require(u.keys()==v.keys() and all(u[k]==v[k] for k in v if k not in ('ns','guest_read_bytes')))
        x,c=archive(d/'own.npz',capture['archive'],31)
        y,p=archive(original/tag/'own.npz',baseline['archive'],31)
        require(np.array_equal(x.view('u4'),y.view('u4')) and np.array_equal(c,p)
                and x[15:].argmax(1).tolist()==stream['tokens'])
        receipts[role]=dict(archive=capture['archive'],selector=r['selector'],scope=b['scope'])
        fields=('gate','perm','energy','bands')
        with np.load(BytesIO(bound_bytes(d/'selector.npz',r['selector'],1<<20)),allow_pickle=False) as z:
            require(set(z.files)=={f't{t}l{i}_{k}' for t,i in sites for k in fields})
            for t,i in sites:
                key=f't{t}l{i}';row=tuple(z[key+'_'+k] for k in fields)
                fact=describe(*row,c[t,i]);fact['pair']=band_pair(row[2])
                if gpu:fact['crossed']=crossed(row,t,(1,))
                summaries.setdefault(key,{})[role]=fact;inputs.setdefault(key,{})[role]=row
    for key,rows in inputs.items():
        summaries[key]['input_comparison']=contrast(rows['dense'],rows['physical'])
    return dict(ordered=ORDERED,ledger=pin,receipts=receipts,sites=summaries)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('original',type=Path);p.add_argument('pin')
    p.add_argument('--cross-on-gpu',action='store_true');a=p.parse_args()
    if a.cross_on_gpu:
        import torch
        from harpq import mixtral_wsl as wsl
        with wsl.gpu_lock(GPU):
            wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU);torch.use_deterministic_algorithms(True)
            result=audit(a.study,a.original,a.pin,True);result.update(replay_gpu=GPU,idle=idle)
    else:result=audit(a.study,a.original,a.pin)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
