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


def audit(study,original,pin,gpu=False,*,mc1=False):
    from harpq.qlayer import micro_pages
    parent_pin='2a3da8b48fceda6650d750ac4fde7a6746353ec7f65cd787732722ccc3ee6a4c' if mc1 else ORDERED
    old=read(original/('verified.json' if mc1 else 'ordered/verified.json'),parent_pin)
    require(not old['passed'] and old['physical_exact']=={'wiki':True,'play':True})
    source='wiki' if mc1 else 'play';length=19 if mc1 else 31
    if mc1:require(old['horizon']==4 and old['periods']['g2-physical-wiki']['ordered_differences']==[[0,20]])
    else:require(old['systems_replication']=={'wiki':1,'play':2})
    prior=ledger(original/'receipts.sha256',old['ledger']);new=ledger(study/'receipts.sha256',pin)
    roles=(('dense','g4-oracle-'+source,4),('physical','g2-physical-'+source,2))
    keys=('scope-start','scope-end','result','stream')
    require(set(new)=={f'{tag}/{k}.json' for _,tag,_ in roles for k in keys})
    sites=selected_sites('mc1-wiki' if mc1 else 'free-play',length);summaries={};inputs={};receipts={};seen=set();prev=0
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
        if mc1:require(r['mc1']==ref['mc1'])
        if role=='dense':
            require(all(r[k]==ref[k] for k in (('inputs','emitted') if mc1 else ('inputs','emitted','rolling_calls'))))
            capture,baseline=r,ref
        else:
            check_policy(r)
            require(all(r[k]==ref[k] for k in ('kernel','index','package','pool','static_gpu','shared_gpu',
                'leaf_queue_kernel','gpu_allocator_cap','host_cap','swap_cap','threads'))
                and r['host_admission']['scope']==b['scope'] and r['host_peak']<=b['peak'])
            capture,baseline=(v['panels']['own'] for v in (r,ref))
            for u,v in zip([capture['prefill'],*capture['steps']],[baseline['prefill'],*baseline['steps']],strict=True):
                require(u.keys()==v.keys() and all(u[k]==v[k] for k in v if k not in ('ns','guest_read_bytes')))
        x,c=archive(d/'own.npz',capture['archive'],length)
        y,p=archive(original/tag/'own.npz',baseline['archive'],length)
        require(np.array_equal(x.view('u4'),y.view('u4')) and np.array_equal(c,p)
                and x[15:].argmax(1).tolist()==stream['tokens'])
        if mc1 and role=='dense':
            selectors=r['selector_widths'];require(set(selectors)==set(map(str,range(16,20))))
            sources=[(f'dense{k}',d/f'width-{k}'/'selector.npz',selectors[str(k)],k) for k in range(16,20)]
        else:sources=[(role,d/'selector.npz',r['selector'],16 if mc1 else 1)]
        receipts[role]=dict(archive=capture['archive'],selectors={k:h for k,_,h,_ in sources},scope=b['scope']) if mc1 else dict(archive=capture['archive'],selector=r['selector'],scope=b['scope'])
        fields=('gate','perm','energy','bands')
        for label,path,h,width in sources:
            with np.load(BytesIO(bound_bytes(path,h,1<<20)),allow_pickle=False) as z:
                require(set(z.files)=={f't{t}l{i}_{k}' for t,i in sites for k in fields})
                for t,i in sites:
                    key=f't{t}l{i}';row=tuple(z[key+'_'+k] for k in fields)
                    pages=micro_pages(row[3]) if mc1 and role=='dense' and width<19 else c[t,i]
                    fact=describe(*row,pages);fact['pair']=band_pair(row[2],(390,330) if mc1 else (338,390))
                    if gpu:fact['crossed']=crossed(row,t,(16,17,18,19) if mc1 else (1,))
                    summaries.setdefault(key,{})[label]=fact;inputs.setdefault(key,{})[label]=row
    for key,rows in inputs.items():
        if mc1:
            summaries[key]['vs_physical']={k:contrast(v,rows['physical']) for k,v in rows.items() if k!='physical'}
            summaries[key]['vs_dense16']={k:contrast(v,rows['dense16']) for k,v in rows.items() if k.startswith('dense')}
        else:summaries[key]['input_comparison']=contrast(rows['dense'],rows['physical'])
    return dict(ordered=parent_pin,ledger=pin,receipts=receipts,sites=summaries)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('original',type=Path);p.add_argument('pin')
    p.add_argument('--cross-on-gpu',action='store_true');p.add_argument('--mc1-down',action='store_true');a=p.parse_args()
    if a.cross_on_gpu:
        import torch
        from harpq import mixtral_wsl as wsl
        with wsl.gpu_lock(GPU):
            wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU);torch.use_deterministic_algorithms(True)
            result=audit(a.study,a.original,a.pin,True,mc1=a.mc1_down);result.update(replay_gpu=GPU,idle=idle)
    else:result=audit(a.study,a.original,a.pin,mc1=a.mc1_down)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
