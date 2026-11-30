"""All-or-nothing replication of autonomous physical quality, never infer parity from matching losses."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_micro_teacher import (QUALITY_PINS,archive,check_policy,check_queue,ledger,position_queue,
                                read,require,row_loss,verified_base,verify_scope,warm_traffic)
from audit_micro_wire import GPU,MAP,MANIFEST,FIT,verify_admission
from audit_page_clamp import PRIOR,compares
from harpq.micro_teacher import panel_row,sentinel_jobs,sentinel_summary
from harpq.page_clamp import pack_bands


def audit(root,pin,parent):
    jobs=sentinel_jobs();tags=[f'g4-{role}{row:03d}-{k}' for k,row,role in jobs]
    pins=ledger(root/'receipts.sha256',pin);old=parent/'teacher64-v1';prior=ledger(old/'receipts.sha256',PRIOR)
    require(set(pins)=={f'{t}/{k}.json' for t in tags for k in ('scope-start','scope-end','result')})
    cases={'wiki':{},'play':{}};seen=set();prev=0;oracle=None
    for tag,(key,row,role) in zip(tags,jobs,strict=True):
        d=root/tag;a,b,r=[read(d/(k+'.json'),pins[f'{tag}/{k}.json']) for k in ('scope-start','scope-end','result')]
        require(verify_scope(a,b,4,prev,seen)=='finished' and b['peak']<=4<<30)
        seen.add(b['scope']);prev=b['end'];verify_admission(GPU,r['idle'])
        require((r['gpu'],r['map'],r['manifest'],r['probe'])==(GPU,MAP,MANIFEST,FIT)
                and 'page_clamp' not in r and 'selector' not in r)
        ref=parent if key=='wiki' else parent/'second-source-score-v1'
        ids=panel_row(ref/'panels/ids.npy',key,row)
        if role=='dense':
            require(oracle is None and ids[:64]==r['inputs'])
            oracle=archive(d/'teacher.npz',r['archive'],64);pack_bands(oracle[1])
            continue
        check_policy(r);oldtag='g4-physical-'+key;pr=read(old/oldtag/'result.json',prior[oldtag+'/result.json'])
        require(all(r[k]==pr[k] for k in ('kernel','index','package','pool','static_gpu','shared_gpu',
              'host_cap','swap_cap','host_study','host_kernel','leaf_queue_kernel','gpu_allocator_cap'))
              and r['host_admission']==dict(gib=4,scope=b['scope'],total_gpu_cap_verified=False)
              and 0<r['host_peak']<=b['peak'] and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap'])
        p=r['panels']['teacher'];f=p['prefill'];steps=p['steps'];base_ctrl=pr['panels']['teacher']
        x,c=archive(d/'teacher.npz',p['archive'],64);pack_bands(c)
        require(f['inputs']==ids[:16] and f['predictions']==x[:16].argmax(1).tolist() and
                f['embedding']==[16*8192]*2 and len(f['pages'])==16 and len(steps)==48)
        base=verified_base(f['base_history'],f['sources'],base_ctrl['prefill']['base_history'])
        for t,v in enumerate(f['pages']):require(check_queue(c[t],position_queue(f['leaf_queue'],32,16,t))==v)
        pre=[base[i]+f['embedding'][i]+sum(v[i] for v in f['pages']) for i in (0,1)]
        bills=[]
        for t,(s,v) in enumerate(zip(steps,base_ctrl['steps'],strict=True),16):
            require(s['input']==ids[t] and s['next']==int(x[t].argmax()) and all(
                    s[k]==v[k] for k in ('base','embedding','sources')) and s['pages']==check_queue(c[t],s['leaf_queue']))
            bills.append(warm_traffic(s))
        post=list(map(sum,zip(*bills)))
        require(pre==[5902041088,5788270592] and post==[81462165504,182578446336])
        q=read(ref/'quality.json',QUALITY_PINS['wikitext' if key=='wiki' else 'shakespeare'])
        j,offset=divmod(row,64)
        ext=read(ref/f'external-{j}/result.json',q['pins'][j*2])
        micro=read(ref/f'micro-{j}/result.json',q['pins'][j*2+1])
        require(ext['panel']==micro['panel'] and len(ext['windows'])==len(micro['windows']['micro'])==64)
        proof=compares(x,c,*oracle)
        cases[key][row]=dict(strict=proof['full']['passed'],vs_dense64=proof,physical_nll=row_loss(x,ids),
             dense64_nll=row_loss(oracle[0],ids),archived_harp_nll=micro['windows']['micro'][offset],
             external_nll=ext['windows'][offset],prefill_file_h2d=pre,decode_file_h2d=post,host_peak=b['peak'])
        oracle=None
    return dict(ledger=pin,prior=PRIOR,sources={k:sentinel_summary(v) for k,v in cases.items()},rows=cases)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('pin')
    p.add_argument('confirmation',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.study,a.pin,a.confirmation),sort_keys=True,allow_nan=False))
