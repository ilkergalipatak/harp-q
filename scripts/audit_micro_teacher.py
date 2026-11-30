"""Offline audit of all six fixed-history scopes, including unsuccessful numerical gates."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from audit_micro_layer_clock import LAYER
from audit_micro_wire import archive,compare_outputs,check_policy,read,require,verify_admission,GPU,PERIODS,MAP,MANIFEST,FIT
from audit_mistral_window_risk import QUALITY_PINS
from harpq.lazy_experts import bound_bytes
from harpq.micro_prefill import position_queue,verified_base
from harpq.micro_teacher import first_row,row_loss
from harpq.qscan import check_queue
from harpq.qsmall import verify_scope,warm_traffic


def ledger(path,pin):
    rows=[x.split() for x in bound_bytes(path,pin,8192).decode().splitlines()]
    table={k:h for h,k in rows};require(len(rows)==len(table));return table


def audit(root,pin,ref,old):
    pins=ledger(root/'receipts.sha256',pin);prior=ledger(old/'receipts.sha256',LAYER)
    require(set(pins)=={f'{t}/{n}.json' for t in PERIODS for n in ('scope-start','scope-end','result')})
    ids={};gold={};oracles={};first={};cross={};periods={};seen=set();previous=0
    for key,name,d in [('wiki','wikitext',ref),('play','shakespeare',ref/'second-source-score-v1')]:
        q=read(d/'quality.json',QUALITY_PINS[name])
        ids[key]=first_row(d/'panels/ids.npy',key)
        micro=read(d/'micro-0/result.json',q['pins'][1])
        gold[key]=micro['windows']['micro'][0]
    for tag in PERIODS:
        g=int(tag[1]);key=tag.rsplit('-',1)[1];row=ids[key];d=root/tag
        def get(n):return read(d/(n+'.json'),pins[f'{tag}/{n}.json'])
        a,b,r=get('scope-start'),get('scope-end'),get('result')
        require(verify_scope(a,b,g,previous,seen)=='finished' and b['peak']<=g<<30)
        seen.add(b['scope']);previous=b['end'];verify_admission(GPU,r['idle'])
        require((r['gpu'],r['manifest'],r['map'],r['probe'])==(GPU,MANIFEST,MAP,FIT))
        if '-oracle-' in tag:
            require(r['inputs']==row[:64]);x,c=oracles[key]=archive(d/'teacher.npz',r['archive'],64)
            nll=row_loss(x,row);delta=nll-gold[key]
            periods[tag]=dict(nll=nll,archived_delta=delta,passed=abs(delta)<=1e-4)
            continue
        oldr=read(old/tag/'result.json',prior[f'{tag}/result.json'])
        check_policy(r)
        require(all(r[k]==oldr[k] for k in ('kernel','index','package','pool','static_gpu','shared_gpu',
            'host_cap','swap_cap','host_study','host_kernel','leaf_queue_kernel','gpu_allocator_cap')) and
            r['host_admission']==dict(gib=g,scope=b['scope'],total_gpu_cap_verified=False) and
            0<r['host_peak']<=b['peak'] and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap']
            and set(r['panels'])=={'teacher'})
        p=r['panels']['teacher'];f=p['prefill'];steps=p['steps'];control=oldr['panels']['own']
        x,c=archive(d/'teacher.npz',p['archive'],64)
        require(f['inputs']==row[:16] and f['predictions']==x[:16].argmax(1).tolist() and
                f['embedding']==[16*8192]*2 and len(f['pages'])==16 and len(steps)==48)
        base=verified_base(f['base_history'],f['sources'],control['prefill']['base_history'])
        for j,paid in enumerate(f['pages']):
            require(check_queue(c[j],position_queue(f['leaf_queue'],32,16,j))==paid)
        prefill=[base[i]+f['embedding'][i]+sum(t[i] for t in f['pages']) for i in (0,1)]
        require(prefill==[5902041088,5788270592])
        billed=[]
        for t,step in enumerate(steps,16):
            require(step['input']==row[t] and step['next']==int(x[t].argmax()) and
                    all(step[k]==control['steps'][1][k] for k in ('base','embedding','sources')) and
                    step['pages']==check_queue(c[t],step['leaf_queue']))
            billed.append(warm_traffic(step))
        nll=row_loss(x,row);delta=nll-gold[key];proof=compare_outputs(x,c,oracles[key])
        periods[tag]=dict(nll=nll,archived_delta=delta,proof=proof,passed=proof['passed'] and abs(delta)<=1e-4,
            prefill_file_h2d=prefill,decode_file_h2d=list(map(sum,zip(*billed))),host_peak=b['peak'],
            torch_peak_reserved=r['peak_reserved'],guest_decode_read_bytes=sum(s['guest_read_bytes'] for s in steps))
        if key not in first:first[key]=(x,c)
        else:cross[key]=bool(np.array_equal(x.view('u4'),first[key][0].view('u4')) and np.array_equal(c,first[key][1]))
    return dict(ledger=pin,gold=gold,periods=periods,cross_exact=cross,
                passed=set(cross)==set(ids) and all(cross.values()) and all(v['passed'] for v in periods.values()))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('pin')
    p.add_argument('confirmation',type=Path);p.add_argument('layer_ref',type=Path)
    a=p.parse_args();print(json.dumps(audit(a.study,a.pin,a.confirmation,a.layer_ref),sort_keys=True,allow_nan=False))
