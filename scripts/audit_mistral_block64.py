"""Separate physical causal scoring, same-shape dense and online-equivalence checks."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_micro_teacher import (QUALITY_PINS,archive,check_policy,check_queue,compare_outputs,
    ledger,position_queue,read,require,row_loss,verified_base,verify_scope)
from audit_micro_wire import GPU,MAP,MANIFEST,FIT,verify_admission
from audit_page_clamp import PRIOR
from harpq.micro_teacher import block_history,block_jobs,panel_row
from harpq.layer_replay import replication_jobs,require_exact_qualification,verify_visits
from harpq.lazy_experts import bound_bytes


def same_bits(pair,other):
    return np.array_equal(pair[0].view('u4'),other[0].view('u4')) and np.array_equal(pair[1],other[1])


def verified_row(d,r,a,g,stop,ids,layer_replay,*,fixed_policy=None):
    if fixed_policy is None:require('fixed_bands' not in r)
    else:require(layer_replay and fixed_policy in ('reload','retain') and
                 r['fixed_bands']==dict(policy=fixed_policy,slot_bytes=472*4096))
    require((r['gpu'],r['manifest'],r['map'],r['probe'])==(GPU,MANIFEST,MAP,FIT)
            and all(r[k]==a[k] for k in ('kernel','index','package','static_gpu','shared_gpu',
                'host_cap','swap_cap','host_study','host_kernel','leaf_queue_kernel','gpu_allocator_cap'))
            and r['host_admission']==dict(gib=g,scope=stop['scope'],total_gpu_cap_verified=False)
            and 0<r['host_peak']<=stop['peak'] and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap']
            and set(r['panels'])=={'teacher'} and not {'page_clamp','selector'}&r.keys())
    if layer_replay:
        require(r['layer_replay']==[16,48] and 'causal_block' not in r
                and r['pool']=={'gpu':162791424,'ram':0})
    else:require(r['causal_block']==64 and 'layer_replay' not in r and r['pool']==a['pool'])
    panel=r['panels']['teacher'];f=panel['prefill'];x,c=archive(d/'teacher.npz',panel['archive'],64)
    ar=a['panels']['teacher'];cold=ar['prefill']['base_history']
    if layer_replay:
        require(len(f['visits'])==32 and f['kv']==[[64,64]]*32 and len(cold)==224)
        layer_bills=[verify_visits(v,cold[i*7:i*7+7]) for i,v in enumerate(f['visits'])]
        base=list(map(sum,zip(*layer_bills)))
        require(max(b[1] for b in layer_bills)==r['pool']['gpu'])
    else:base=verified_base(f['base_history'],f['sources'],cold)
    require(panel['steps']==[] and f['inputs']==ids and f['predictions']==x.argmax(axis=1).tolist()
            and f['embedding']==[64*8192]*2 and len(f['pages'])==64)
    for j,paid in enumerate(f['pages']):
        receipts=position_queue(f['leaf_queue'],32,64,j)
        if fixed_policy:
            from harpq.fixed_band_evidence import checked_receipt
            expected=checked_receipt(c[j],receipts,c[j-1] if j else None,fixed_policy)
        else:expected=check_queue(c[j],receipts)
        require(expected==paid)
    bill=[base[i]+f['embedding'][i]+sum(t[i] for t in f['pages']) for i in (0,1)]
    require(bill==([4974444544,4860674048] if fixed_policy=='retain' else [8872001536,8758231040])
            and f['guest_read_bytes']>=bill[0])
    info=dict(file_h2d=bill,host_peak=stop['peak'],torch_peak=r['peak_reserved'])
    return x,c,info


def report(root,pin,confirmation,*,layer_replay=False,sentinel_qualification=None):
    replication=sentinel_qualification is not None
    if replication and not layer_replay:raise ValueError('replication uses online-shape replay only')
    pins=ledger(root/'receipts.sha256',pin);old=confirmation/'teacher64-v1'
    prev_pins=ledger(old/'receipts.sha256',PRIOR)
    jobs=[(g,key,0,rev,f'g{g}-{"reverse" if rev else "block"}-{key}') for g,key,rev in block_jobs()]
    if replication:
        require_exact_qualification(read(confirmation/'layer-replay-v1/result.json',sentinel_qualification))
        old=confirmation/'physical-sentinels-v1'
        prev_pins=ledger(old/'receipts.sha256','367d4f130ae03def4741ce3463644da4d666a41f5013760ee3c157a624bcbac0')
        jobs=[(4,key,i,False,f'g4-replay{i:03d}-{key}') for key,i in replication_jobs()]
    require(set(pins)=={tag+'/'+kind+'.json' for *_,tag in jobs for kind in ('scope-start','scope-end','result')})
    end=0;seen=set();baseline={};by_budget={};causal={};results={}
    for g,key,row_i,rev,tag in jobs:
        d=root/tag;start,stop=[read(d/(s+'.json'),pins[f'{tag}/{s}.json']) for s in ('scope-start','scope-end')]
        r=json.loads(bound_bytes(d/'result.json',pins[f'{tag}/result.json'],2<<20 if layer_replay else 1<<20))
        require(verify_scope(start,stop,g,end,seen)=='finished' and stop['peak']<=g<<30)
        seen.add(stop['scope']);end=stop['end'];check_policy(r);verify_admission(GPU,r['idle'])
        pt=f'g{g}-physical{row_i:03d}-{key}' if replication else f'g{g}-physical-{key}'
        a=read(old/pt/'result.json',prev_pins[f'{pt}/result.json'])
        folder=confirmation if key=='wiki' else confirmation/'second-source-score-v1'
        row=panel_row(folder/'panels/ids.npy',key,row_i);ids=block_history(row,rev)
        x,c,info=verified_row(d,r,a,g,stop,ids,layer_replay)
        ar=a['panels']['teacher']
        if rev:
            ref=baseline[4,key]
            require(ids[16:]!=row[16:64] and ids[:16]==row[:16])
            causal[key]=same_bits((x[:16],c[:16]),(ref[0][:16],ref[1][:16]))
        else:
            if not replication:baseline[g,key]=(x,c)
            ctrltag=f'g4-dense{row_i:03d}-{key}' if replication else f'g4-oracle-{key}'
            control=read(old/ctrltag/'result.json',prev_pins[f'{ctrltag}/result.json'])
            require(control['inputs']==ids)
            dense=archive(old/ctrltag/'teacher.npz',control['archive'],64);stream=archive(old/pt/'teacher.npz',ar['archive'],64)
            q=read(folder/'quality.json',QUALITY_PINS['wikitext' if key=='wiki' else 'shakespeare'])
            batch,offset=divmod(row_i,64)
            past=read(folder/f'micro-{batch}/result.json',q['pins'][batch*2+1])['windows']['micro'][offset]
            loss=row_loss(x,row);diff=loss-past
            info.update(dense=compare_outputs(x,c,dense),online=compare_outputs(x,c,stream),
                        nll=loss,delta_archived=diff,delta_online=loss-row_loss(stream[0],row))
            if layer_replay:
                info.update(online_score_bits=bool(np.array_equal(x.view('u4'),stream[0].view('u4'))),
                            online_rank_bits=bool(np.array_equal(c,stream[1])))
        results[tag]=info
    if replication:
        return dict(ledger=pin,qualification=sentinel_qualification,periods=results,
                    online_exact=all(v['online_score_bits'] and v['online_rank_bits'] for v in results.values()),
                    dense_quality_pass=all(v['dense']['passed'] and abs(v['delta_archived'])<=1e-4
                                           for v in results.values()),latency_claim=False)
    by_budget={k:same_bits(baseline[2,k],baseline[4,k]) for k in ('wiki','play')}
    valid=all(causal.values()) and all(by_budget.values())
    original=[v for v in results.values() if 'dense' in v]
    extra=({'online_exact':valid and all(v['online_score_bits'] and v['online_rank_bits'] for v in original)}
           if layer_replay else {})
    return dict(ledger=pin,periods=results,cross_budget=by_budget,causal_prefix=causal,**extra,
                dense_quality_pass=valid and all(v['dense']['passed'] and abs(v['delta_archived'])<=1e-4 for v in original),
                online_equivalence=valid and all(v['online']['passed'] for v in original),latency_claim=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('pin')
    p.add_argument('confirmation',type=Path);p.add_argument('--layer-replay',action='store_true')
    p.add_argument('--sentinel-qualification',metavar='PRIMARY_RESULT_SHA');a=p.parse_args()
    print(json.dumps(report(a.root,a.pin,a.confirmation,layer_replay=a.layer_replay,
                            sentinel_qualification=a.sentinel_qualification),allow_nan=False,sort_keys=True))
