"""Reconcile nested extent clocks to real model wall intervals; no timing extrapolation."""
import argparse
import json
from pathlib import Path
from statistics import median

from audit_compact_budget import bound, read, require
from audit_memory_envelope import RECEIPT_SHA
from audit_model_phases import cuda_events, host_report, inventory
from audit_stage_source import model_arms
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROJECTIONS
from harpq.model_phases import activity_stats, extent_partition


def audit(a):
    ref=read(bound(a.extent_reference,'c9bad6d1f0824e8c724486e6eb12dd8e50afed31f33337b9004a969ed9995609'))
    off=sha256_file(a.normal);release=sha256_file(a.release);on=sha256_file(a.diag)
    require(off==ref['library'] and on not in (release,off),'wrong baseline or identical builds')
    labels=('extentClockOffA','extentClockOnA','extentClockOnB','extentClockOffB',
            'extentClockOnC','extentClockOffC','extentClockOffD','extentClockOnD')
    instrumented={labels[1],labels[2],labels[4],labels[7]}
    cases=[(name,'extent',on if name in instrumented else (off if i<4 else release))
           for i,name in enumerate(labels)]
    arms,warm,logits=model_arms(a,cases,phase_cases=instrumented)
    require(warm==ref['warm'] and logits==ref['logits'],'unbound prior W6 trajectory')
    full=a.root/'fixtures/full'
    receipt=read(bound(full/'receipt.json',RECEIPT_SHA))
    inv=inventory(read(bound(full/'weights/manifest.json',receipt['manifest_sha256'])))
    order=[f'model.layers.{i}.{p}' for i in range(32) for p in PROJECTIONS]
    expected=ref['arms']['vecExtentA']['groups']
    for name in labels:
        path=a.root/name;u=read(path/'native.json');arm=arms[name]
        cumulative=u['extent_groups']
        require([x-y for x,y in zip(cumulative,[0]+cumulative[:-1],strict=True)]==expected
                and u['native_peaks']['host_slot']==4*262144 and u['native_peaks']['gpu_slot']==262144,
                'different extent plan or working buffers')
        if name not in instrumented:continue
        raw=path/'phases.json'
        series=host_report(raw,order,inv,u['steps'][0],on,schema=2)
        steps=read(raw)['steps']
        # First two forwards share one observed prompt interval. Do not invent two wall clocks.
        p1,p2=[extent_partition(steps[i],expected[i],series[i]['native_ns']) for i in (0,1)]
        prefill={k:v+p2[k] for k,v in p1.items()}
        prefill['outside_native']=arm['prefill_ns']-sum(prefill.values())
        require(prefill['outside_native']>=0,'overlapping prompt windows')
        arm['prefill_parts_ns']=prefill
        arm['decode_parts_ns']=[extent_partition(rows,groups,wall) for rows,groups,wall
                                in zip(steps[2:],expected[2:],arm['decode_ns'],strict=True)]
        arm['phases_sha256']=sha256_file(raw)
    result=dict(arms=arms,original=off,normal=release,diagnostic=on,logits=logits,warm=warm,groups=expected,
                timing_pairs=['C','D'],excluded_pairs={'A':'diagnostic configuration overlapped the final control token',
                                                      'B':'separate profiler launch overlapped the final control token'},
                diagnostic_overhead_pct=[100*(median(arms['extentClockOn'+s]['decode_ns'])/
                                              median(arms['extentClockOff'+s]['decode_ns'])-1) for s in 'CD'])
    if a.device:
        d=a.device;u=read(d/'native.json');v=read(a.root/'extentClockOffD'/'native.json')
        keys=('ids','steps','kv_bytes','logits','occupied','library','receipt','source_mode','source_opens','extent_groups')
        require(u.get('capture')=='uncapped-first-decode-forward' and u['probe'] is None and
                all(u[k]==v[k] for k in keys) and [e[1] for e in u['events']]==arms[labels[0]]['tokens'],
                'wrong device trace context')
        require(read(a.root/labels[-1]/'native.json')['events'][-1][-1]<u['events'][0][2],
                'independent capture must start after the last timing endpoint')
        bound(d/'logits.npy',logits)
        result['device']=activity_stats(cuda_events(d/'warm.sqlite'),warm,len(order))
        result['device']['sqlite']=sha256_file(d/'warm.sqlite')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('root','ids','prior','extent-reference','normal','release','diag','device','output'):
        parser.add_argument('--'+key,type=Path,required=key!='device')
    args=parser.parse_args();result=audit(args)
    with args.output.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print('diagnostic overhead (%):',result['diagnostic_overhead_pct'])
    for name,arm in result['arms'].items():
        print(name,'warm s:',[round(x/1e9,4) for x in arm['decode_ns']])
        parts=arm.get('decode_parts_ns')
        if parts:print('mean ms:',{k:round(sum(r[k] for r in parts)/3e6,2) for k in parts[0]})
    if 'device' in result:print('CUPTI:',result['device'])
