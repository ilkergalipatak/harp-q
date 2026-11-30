"""Verify oracle-aided page interventions against sealed independent and autonomous histories."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_micro_teacher import (archive,check_policy,check_queue,compare_outputs,first_row,ledger,
                                position_queue,read,require,row_loss,verified_base,verify_scope,warm_traffic)
from audit_micro_wire import GPU,MAP,MANIFEST,FIT,verify_admission
from harpq.lazy_experts import bound_bytes
from harpq.page_clamp import PINS,JOBS,SHAPE,pack_bands,verify_applied

PRIOR='7efd2f866b87e9a2e893cc126bfd91e69736b67d2e79b2ee98117b9c9279afee'


def compares(x,c,y,p):
    return {k:compare_outputs(x[s],c[s],(y[s],p[s])) for k,s in
            [('full',slice(None)),('prefill',slice(0,16)),('decode',slice(16,64))]}


def audit(root,pin,parent):
    old=parent/'teacher64-v1';pins=ledger(root/'receipts.sha256',pin)
    prior=ledger(old/'receipts.sha256',PRIOR)
    require(set(pins)=={f'g2-{arm}-{key}/{k}.json' for arm,key in JOBS for k in ('scope-start','scope-end','result')})
    seen=set();previous=0;out={};full_prefix={};baseline={}
    for arm,key in JOBS:
        tag=f'g2-{arm}-{key}';d=root/tag
        a,b,r=[read(d/(k+'.json'),pins[f'{tag}/{k}.json']) for k in ('scope-start','scope-end','result')]
        require(verify_scope(a,b,2,previous,seen)=='finished' and b['peak']<=2<<30)
        previous=b['end'];seen.add(b['scope']);check_policy(r);verify_admission(GPU,r['idle'])
        ref='g2-physical-'+key;pr=read(old/ref/'result.json',prior[ref+'/result.json'])
        require((r['gpu'],r['manifest'],r['map'],r['probe'])==(GPU,MANIFEST,MAP,FIT)
            and all(r[k]==pr[k] for k in ('kernel','index','package','pool','static_gpu','shared_gpu',
                'host_cap','swap_cap','host_study','host_kernel','leaf_queue_kernel','gpu_allocator_cap'))
            and r['host_admission']==dict(gib=2,scope=b['scope'],total_gpu_cap_verified=False)
            and 0<r['host_peak']<=b['peak'] and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap'])
        row=first_row((parent if key=='wiki' else parent/'second-source-score-v1')/'panels/ids.npy',key)
        o='g4-oracle-'+key;dr=read(old/o/'result.json',prior[o+'/result.json'])
        require(dr['inputs']==row[:64] and dr['archive']==PINS[key][0])
        y,p=archive(old/o/'teacher.npz',dr['archive'],64)
        oldpanel=pr['panels']['teacher'];auto,ar=archive(old/ref/'teacher.npz',oldpanel['archive'],64)
        panel=r['panels']['teacher'];x,c=archive(d/'teacher.npz',panel['archive'],64)
        clamp=r['page_clamp'];dense=pack_bands(p)
        require((clamp['phase'],clamp['panel'],clamp['plan'])==(arm,key,PINS[key][1])
                and sha256(dense.tobytes()).hexdigest()==clamp['plan'])
        natural=np.frombuffer(bound_bytes(d/'natural.bands',clamp['natural'],64*32*59*2),dtype='<u2').reshape(SHAPE)
        trace=verify_applied(arm,dense,natural,c)
        f=panel['prefill'];steps=panel['steps'];of=oldpanel['prefill']
        require(f['inputs']==row[:16] and f['predictions']==x[:16].argmax(1).tolist()
                and f['embedding']==of['embedding']==[16*8192]*2 and len(f['pages'])==16 and len(steps)==48)
        base=verified_base(f['base_history'],f['sources'],of['base_history'])
        for j,paid in enumerate(f['pages']):
            require(check_queue(c[j],position_queue(f['leaf_queue'],32,16,j))==paid)
        pre=[base[i]+f['embedding'][i]+sum(v[i] for v in f['pages']) for i in (0,1)]
        bills=[]
        for t,(s,v) in enumerate(zip(steps,oldpanel['steps'],strict=True),16):
            require(s['input']==row[t] and s['next']==int(x[t].argmax()) and
                    all(s[k]==v[k] for k in ('base','embedding','sources')) and s['pages']==check_queue(c[t],s['leaf_queue']))
            bills.append(warm_traffic(s))
        post=list(map(sum,zip(*bills)))
        require(pre==[5902041088,5788270592] and post==[166812057600,182578446336])
        if key not in baseline:baseline[key]=compares(auto,ar,y,p)
        against=compares(x,c,y,p);other=compares(x,c,auto,ar)
        if arm=='all':full_prefix[key]=(x[:16].copy(),c[:16].copy())
        if arm in ('prefill','decode'):
            expected=full_prefix[key] if arm=='prefill' else (auto[:16],ar[:16])
            require(np.array_equal(x[:16].view('u4'),expected[0].view('u4')) and np.array_equal(c[:16],expected[1]))
        out[tag]=dict(trace=trace,vs_dense=against,vs_autonomous=other,
                      max_error_reduction=1-against['full']['max_abs']/baseline[key]['full']['max_abs'],
                      delta_nll_vs_dense=row_loss(x,row)-row_loss(y,row),
                      prefill_file_h2d=pre,decode_file_h2d=post,host_peak=b['peak'])
    return dict(ledger=pin,prior=PRIOR,baseline=baseline,interventions=out)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('pin')
    p.add_argument('confirmation',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.study,a.pin,a.confirmation),sort_keys=True,allow_nan=False))
