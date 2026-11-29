"""Offline replay of a phase switch from actual block outputs and direct-read identities."""
import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path

import numpy as np

from audit_mixtral_traffic import inventory,verify_trace
from audit_mixtral_vo import checked,outcomes,step_io
from check_routed_experts import require
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_phase import ARMS,GROUPS,ORDER,check_history,depths,frames,gate,packet_plan,read_panel
from harpq import mixtral_horizon as horizon
from harpq import mixtral_wsl as wsl
from harpq.mixtral_plan import FIRST_SHA
from harpq.moe_demand import group_options
from harpq.router_changes import classify
from mixtral_panel_inputs import RECEIPT,TABLE

def tensor_shapes(n):
    return dict(hidden=(n,4096),router=(n,8),top2=(n,2),key=(1,8,n,128),value=(1,8,n,128))


def all_arrays(root,mode,p,pin,count,shapes,wsl_gpu=None):
    rows=outcomes(root,mode,p,pin,count,wsl_gpu=wsl_gpu)
    return rows,[checked(root/f'{i}.npz',r,shapes) for i,r in enumerate(rows)]


def clocks(root,p,pin,trace):
    data=[]
    for t in range(len(ORDER)):
        name=f'clock{t}-{p}'
        rows=outcomes(root/name,'clock',p,pin,7)
        require(not any('harpq_extent' in l for l in (root/(name+'.stderr')).read_text().splitlines()),
                'read witness enabled during clocks')
        for row,ref in zip(rows,trace,strict=True):
            require(row['hashes']==ref['hashes'] and row['steps']==ref['steps'] and
                    len(row['clocks'])==len(GROUPS) and min(row['clocks'])>0,'unmatched clock worker')
        ts=np.array([r['clocks'] for r in rows[1:]],dtype='i8')
        data.append(dict(prefill=float(np.median(ts[:,0])/1e6),decode=float(np.median(ts[:,1:])/1e6),
                         samples_ns=ts.tolist()))
    return data


def compare_arm(a,p,pin,gold,layouts,packets,shapes):
    root=a.root/'workers'
    n=shapes['hidden'][0]
    gpu=getattr(a,'wsl_gpu',None)
    _,dense=all_arrays(root/f'dense{p}','dense',p,pin,len(gold),shapes,gpu)
    trace,actual=all_arrays(root/f'trace{p}','trace',p,pin,len(gold),shapes,gpu)
    traffic=[Counter(),Counter()];counts=[Counter(),Counter()];errors=Counter();cases=[]
    for i,(y,q,bf,report) in enumerate(zip(actual,dense,gold,trace,strict=True)):
        require(np.array_equal(y['top2'],q['top2']),'ordered routes disagree with dense oracle')
        for k in ('router','hidden','key','value'):
            require(np.allclose(y[k],q[k],atol=.002,rtol=.002),'native/dense mismatch: '+k)
            errors[k]=max(errors[k],float(np.max(np.abs(y[k]-q[k]))))
        require(not report['clocks'],'unexpected trace clocks')
        for (pos,pairs),s in zip(frames(q['top2'].tolist(),n),report['steps'],strict=True):
            step_io(pairs,s,layouts,depths(p,pos,n))
            if i:
                for label,part in s.items():
                    traffic[int(pos>0)].update({label+'_'+k:v for k,v in part.items()})
        if i:
            kinds=[classify(z0,r0,z,r)['change'] for z0,r0,z,r in
                   zip(bf['router'],bf['top2'],y['router'],y['top2'],strict=True)]
            counts[0].update(kinds[:6]);counts[1].update(kinds[6:])
            def rel(s):
                v=bf['hidden'][s].astype('f8')
                return float(np.linalg.norm(y['hidden'][s]-v)/np.linalg.norm(v))
            cases.append(dict(top2=y['top2'].tolist(),change=kinds,hidden_rel=[rel(slice(6)),rel(slice(6,None))]))
            if a.long_decode:cases[-1]['decode_relative_l2']=horizon.token_errors(y['hidden'],bf['hidden']).tolist()
    path=root/f'trace{p}.stderr'
    with path.open() as f:
        verify_trace(f,chain.from_iterable(packet_plan(p,i,q['top2'].tolist(),layouts,packets,n) for i,q in enumerate(dense)))
    stats=dict(traffic=traffic,categories=counts,cases=cases,oracle_max_abs=errors,trace_sha=sha256_file(path))
    if not a.long_decode:stats['clocks']=clocks(root,p,pin,trace)
    return actual,stats


def audit(a):
    meta=a.root/'inputs/meta.json';pin=sha256_file(meta);ids=read_panel(a.panel,long_decode=a.long_decode)
    require(json.loads(meta.read_bytes())==dict(ids=ids.tolist(),shard=FIRST_SHA,
            rows=sha256_file(a.root/'inputs/rows.npy')),'unbound embeddings')
    receipt=json.loads(bound_bytes(a.package/'receipt.json',RECEIPT,65536))
    group_options(a.package,RECEIPT,'demand-stage',TABLE)
    layouts,packets=inventory(a.package,receipt)
    report=replay(a,ids,pin,layouts,packets,tensor_shapes(ids.shape[1]))
    with a.out.open('x') as f:json.dump(report,f,sort_keys=True,allow_nan=False)


def replay(a,ids,pin,layouts,packets,shapes):
    root=a.root/'workers'
    long=a.long_decode
    active=horizon.ARMS if long else ARMS
    n=horizon.LENGTH if long else 14
    require(ids.shape==((len(horizon.ROWS) if long else 7),n) and shapes['hidden'][0]==n,'wrong protocol geometry')
    gpu=getattr(a,'wsl_gpu',None)
    if gpu and not long:raise ValueError('WSL replication is for long decode only')
    _,gold=all_arrays(root/'bf16','bf16',0,pin,len(ids),shapes,gpu)
    arms={};ys={};decisions={}
    for p in active:ys[p],arms[p]=compare_arm(a,p,pin,gold,layouts,packets,shapes)
    for m,h in (((32,33),) if long else ((32,33),(42,44))):
        for mix,hi,lo in zip(ys[m],ys[h],ys[22],strict=True):
            check_history(mix,hi,lo,n)
            require(all(np.array_equal(mix[k][:6],hi[k][:6]) for k in ('hidden','router','top2')),
                    'prefill mismatch against always-high twin')
        if long:continue
        def metrics(p):
            misses=np.array([k in ('one','two') for c in arms[p]['cases'] for k in c['change'][6:]])
            io=arms[p]['traffic'][1]
            return misses,io['att_ssd_physical']+io['expert_ssd_physical'],[r['decode'] for r in arms[p]['clocks']]
        x,b,t=metrics(h);y,c,u=metrics(m)
        decisions[m]=dict(gate=gate(int(x.sum()),int(y.sum()),b,c,t,u),
            rescued=int((x & ~y).sum()),broken=int((~x & y).sum()),saved_bytes=b-c,
            saved_bytes_pct=100*(1-c/b),saved_ms_pct=(100*(1-np.array(u)/t)).tolist())
    jobs=['bf16',*(f'{m}{p}' for p in active for m in ('dense','trace'))]
    if not long:jobs.extend(f'clock{t}-{p}' for t,order in enumerate(ORDER) for p in order)
    require((a.root/'workers.log').read_text().splitlines()==[s+' '+n for n in jobs for s in ('starting','completed')],
            'wrong worker order')
    report=dict(panel=pin,receipt=RECEIPT,ids=ids[1:].tolist(),bf16=[y['top2'].tolist() for y in gold[1:]],
                arms=arms,decisions=decisions)
    if long:
        if gpu:
            samples={name:json.loads((root/(name+'.gpu.json')).read_text()) for name in jobs}
            for pair in samples.values():wsl.verify_admission(gpu,pair)
            report.update(profile=wsl.PROFILE,wsl_gpu=gpu,trace_library=wsl.TRACE_SHA,gpu_admission=samples)
        report['fidelity']=horizon.fidelity(*[[case['decode_relative_l2'] for case in arms[p]['cases']]
                                               for p in (22,32,33)])
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--long-decode',action='store_true')
    p.add_argument('--wsl-gpu',type=wsl.full_gpu)
    for k in ('root','package','panel','out'):p.add_argument('--'+k,type=Path,required=True)
    audit(p.parse_args())
