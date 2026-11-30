"""Separate physical causal scoring, same-shape dense and online-equivalence checks."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_micro_teacher import (QUALITY_PINS,archive,check_policy,check_queue,compare_outputs,first_row,
    ledger,position_queue,read,require,row_loss,verified_base,verify_scope)
from audit_micro_wire import GPU,MAP,MANIFEST,FIT,verify_admission
from audit_page_clamp import PRIOR
from harpq.micro_teacher import block_history,block_jobs


def same_bits(pair,other):
    return np.array_equal(pair[0].view('u4'),other[0].view('u4')) and np.array_equal(pair[1],other[1])


def report(root,pin,confirmation):
    pins=ledger(root/'receipts.sha256',pin);old=confirmation/'teacher64-v1'
    prev_pins=ledger(old/'receipts.sha256',PRIOR)
    jobs=[(g,key,rev,f'g{g}-{"reverse" if rev else "block"}-{key}') for g,key,rev in block_jobs()]
    require(set(pins)=={tag+'/'+kind+'.json' for _,_,_,tag in jobs for kind in ('scope-start','scope-end','result')})
    end=0;seen=set();baseline={};by_budget={};causal={};results={}
    for g,key,rev,tag in jobs:
        d=root/tag;start,stop,r=[read(d/(s+'.json'),pins[f'{tag}/{s}.json']) for s in ('scope-start','scope-end','result')]
        require(verify_scope(start,stop,g,end,seen)=='finished' and stop['peak']<=g<<30)
        seen.add(stop['scope']);end=stop['end'];check_policy(r);verify_admission(GPU,r['idle'])
        pt=f'g{g}-physical-{key}';a=read(old/pt/'result.json',prev_pins[f'{pt}/result.json'])
        require((r['gpu'],r['manifest'],r['map'],r['probe'])==(GPU,MANIFEST,MAP,FIT)
                and all(r[k]==a[k] for k in ('kernel','index','package','pool','static_gpu','shared_gpu',
                    'host_cap','swap_cap','host_study','host_kernel','leaf_queue_kernel','gpu_allocator_cap'))
                and r['host_admission']==dict(gib=g,scope=stop['scope'],total_gpu_cap_verified=False)
                and 0<r['host_peak']<=stop['peak'] and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap']
                and r['causal_block']==64 and set(r['panels'])=={'teacher'} and not {'page_clamp','selector'}&r.keys())
        folder=confirmation if key=='wiki' else confirmation/'second-source-score-v1'
        row=first_row(folder/'panels/ids.npy',key);ids=block_history(row,rev)
        panel=r['panels']['teacher'];f=panel['prefill'];x,c=archive(d/'teacher.npz',panel['archive'],64)
        ar=a['panels']['teacher'];base=verified_base(f['base_history'],f['sources'],ar['prefill']['base_history'])
        require(panel['steps']==[] and f['inputs']==ids and f['predictions']==x.argmax(axis=1).tolist()
                and f['embedding']==[64*8192]*2 and len(f['pages'])==64)
        for j,paid in enumerate(f['pages']):require(check_queue(c[j],position_queue(f['leaf_queue'],32,64,j))==paid)
        bill=[base[i]+f['embedding'][i]+sum(t[i] for t in f['pages']) for i in (0,1)]
        require(bill==[8872001536,8758231040] and f['guest_read_bytes']>=bill[0])
        info=dict(file_h2d=bill,host_peak=stop['peak'],torch_peak=r['peak_reserved'])
        if rev:
            ref=baseline[4,key]
            require(ids[16:]!=row[16:64] and ids[:16]==row[:16])
            causal[key]=same_bits((x[:16],c[:16]),(ref[0][:16],ref[1][:16]))
        else:
            baseline[g,key]=(x,c)
            ctrltag=f'g4-oracle-{key}';control=read(old/ctrltag/'result.json',prev_pins[f'{ctrltag}/result.json'])
            require(control['inputs']==ids)
            dense=archive(old/ctrltag/'teacher.npz',control['archive'],64);stream=archive(old/pt/'teacher.npz',ar['archive'],64)
            q=read(folder/'quality.json',QUALITY_PINS['wikitext' if key=='wiki' else 'shakespeare'])
            past=read(folder/'micro-0/result.json',q['pins'][1])['windows']['micro'][0]
            loss=row_loss(x,row);diff=loss-past
            info.update(dense=compare_outputs(x,c,dense),online=compare_outputs(x,c,stream),
                        nll=loss,delta_archived=diff,delta_online=loss-row_loss(stream[0],row))
        results[tag]=info
    by_budget={k:same_bits(baseline[2,k],baseline[4,k]) for k in ('wiki','play')}
    valid=all(causal.values()) and all(by_budget.values())
    original=[v for v in results.values() if 'dense' in v]
    return dict(ledger=pin,periods=results,cross_budget=by_budget,causal_prefix=causal,
                dense_quality_pass=valid and all(v['dense']['passed'] and abs(v['delta_archived'])<=1e-4 for v in original),
                online_equivalence=valid and all(v['online']['passed'] for v in original),latency_claim=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('pin')
    p.add_argument('confirmation',type=Path);a=p.parse_args()
    print(json.dumps(report(a.root,a.pin,a.confirmation),allow_nan=False,sort_keys=True))
