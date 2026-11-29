"""Rebuild route accuracy, expected O_DIRECT extents and paired block clocks from artifacts."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

import numpy as np

from audit_mixtral_traffic import inventory, verify_trace
from audit_mistral_quality import IDS_SHA
from check_routed_experts import nominal,require
from harpq.blind_dense import PROMPTS
from harpq.checkpoint_block import ATTN,checkpoint_calls
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_plan import FIRST_SHA
from harpq import mixtral_wsl as wsl
from harpq.mixtral_vo import CLOCK_ORDER,FAST_LIB,decision,packet_plan,panel,stage
from harpq.moe_demand import group_options
from harpq.router_changes import classify
from mixtral_panel_inputs import LIB,RECEIPT,TABLE,select_ids

SHAPES=dict(hidden=(4,4096),router=(4,8),top2=(4,2),key=(1,8,4,128),value=(1,8,4,128))


def outcomes(root,mode,p,pin,count=13,*,wsl_gpu=None):
    r=json.loads((root/'report.json').read_bytes())
    lib=FAST_LIB if mode=='clock' else LIB
    if wsl_gpu is not None:
        require(mode!='clock' and r.get('profile')==wsl.PROFILE and r.get('wsl_gpu')==wsl.full_gpu(wsl_gpu)
                and r.get('torch')=='2.7.1+cu126','wrong WSL replication identity')
        lib=wsl.TRACE_SHA
    else:require('profile' not in r and 'wsl_gpu' not in r,'unexpected WSL evidence')
    require((r['mode'],r['p'],r['panel'],r['lib'],r['receipt'],r['device'],len(r['data']))==
            (mode,p,pin,lib,RECEIPT,'NVIDIA GeForce RTX 4090',count),
            'wrong worker identity or incomplete panel')
    return r['data']


def checked(path,row,shapes=SHAPES):
    with np.load(path,allow_pickle=False) as f:out=dict(f)
    require(set(out)==set(shapes) and all(v.shape==shapes[k] and
            v.dtype==(np.int64 if k=='top2' else np.float32) and np.isfinite(v).all() and
            sha256(v.tobytes()).hexdigest()==row['hashes'][k] for k,v in out.items()),'changed tensor')
    return out


def step_io(rows,step,layouts,p):
    expected={part:Counter() for part in ('att','expert')}
    for n,_ in checkpoint_calls(rows):
        stats=nominal(layouts[n],stage(n,p))
        expected['att' if n in ATTN else 'expert'].update({k:stats[k] for k in
                                                           ('ssd_physical','requests','weight_h2d')})
    require(step==expected,'per-forward packet counters disagree with index')


def audit(a):
    root=a.root/'workers';inputs=a.root/'inputs';meta=inputs/'meta.json'
    pin=sha256_file(meta);m=json.loads(meta.read_bytes())
    require(sha256_file(a.prompts)==PROMPTS and sha256_file(a.old)==IDS_SHA,'wrong split')
    ids=panel(np.load(a.prompts,allow_pickle=False),select_ids(np.load(a.old,allow_pickle=False)))
    require(m==dict(ids=ids.tolist(),rows=sha256_file(inputs/'rows.npy'),shard=FIRST_SHA),'wrong embeddings')
    receipt=json.loads(bound_bytes(a.package/'receipt.json',RECEIPT,65536))
    group_options(a.package,RECEIPT,'demand-stage',TABLE)
    layouts,packets=inventory(a.package,receipt)
    bf_report=outcomes(root/'bf16','bf16',0,pin)
    gold=[checked(root/'bf16'/f'{i}.npz',r) for i,r in enumerate(bf_report)]
    result=dict(panel=pin,ids=ids[1:].tolist(),source=FIRST_SHA,workers={},decisions={})
    need={};times={}
    for p in (2,3,4):
        dd=root/f'dense{p}';tt=root/f'trace{p}'
        dense=outcomes(dd,'dense',p,pin);trace=outcomes(tt,'trace',p,pin)
        errors=Counter();traffic=Counter();categories=Counter();miss=[];routes=[];cases=[]
        for i,(ref,actual,bf) in enumerate(zip(dense,trace,gold,strict=True)):
            y=checked(tt/f'{i}.npz',actual);q=checked(dd/f'{i}.npz',ref)
            require(np.array_equal(y['top2'],q['top2']),'ordered oracle route mismatch')
            rows=q['top2'].tolist();routes.append(rows)
            for k in ('hidden','router','key','value'):
                require(np.allclose(y[k],q[k],atol=.002,rtol=.002),'oracle mismatch: '+k)
                errors[k]=max(errors[k],float(np.max(np.abs(y[k]-q[k]))))
            require(len(actual['steps'])==2 and not actual['clocks'],'invalid trace')
            for routes_step,s in zip((rows[:3],rows[3:]),actual['steps'],strict=True):
                step_io(routes_step,s,layouts,p)
                if i:
                    for part,v in s.items():traffic.update({part+'_'+k:n for k,n in v.items()})
            if i: # same excluded warmup for numerator, denominator and timers
                kinds=[classify(z0,old,z,new)['change'] for z0,old,z,new in
                       zip(bf['router'],bf['top2'],y['router'],y['top2'],strict=True)]
                categories.update(kinds);miss.extend(k in ('one','two') for k in kinds)
                cases.append(dict(bf16=bf['top2'].tolist(),jit=rows,changes=kinds,
                             hidden_rel_l2=float(np.linalg.norm(y['hidden'].astype('f8')-bf['hidden'])/
                                                 np.linalg.norm(bf['hidden'].astype('f8')))))
        stderr=root/f'trace{p}.stderr'
        with stderr.open() as f:verify_trace(f,chain.from_iterable(packet_plan(p,i,rs,layouts,packets)
                                                                 for i,rs in enumerate(routes)))
        clock=[]
        for t in range(3):
            native=outcomes(root/f'clock{t}-{p}','clock',p,pin)
            require(not any('harpq_extent' in line for line in (root/f'clock{t}-{p}.stderr').read_text().splitlines()),
                    'clock includes read witness')
            require(all(row['hashes']==w['hashes'] and row['steps']==w['steps'] and
                        len(row['clocks'])==2 and min(row['clocks'])>0 for row,w in zip(native,trace,strict=True)),
                    'clock/evidence outputs or counters differ')
            samples=[v['clocks'] for v in native[1:]]
            median=(np.median(samples,axis=0)/1e6).tolist()
            clock.append(dict(samples_ns=samples,prefill_ms=median[0],decode_ms=median[1]))
        times[p]=[c['decode_ms'] for c in clock];need[p]=np.array(miss)
        result['workers'][p]=dict(categories=dict(categories),miss=int(need[p].sum()),traffic=dict(traffic),
            bytes=traffic['att_ssd_physical']+traffic['expert_ssd_physical'],clocks=clock,cases=cases,
            trace_sha=sha256_file(stderr),oracle_max_abs=dict(errors))
    order=['bf16',*(f'{m}{p}' for p in (2,3,4) for m in ('dense','trace')),
           *(f'clock{t}-{p}' for t,order in enumerate(CLOCK_ORDER) for p in order)]
    require((a.root/'workers.log').read_text().splitlines()==[s+' '+n for n in order for s in ('starting','completed')],
            'incomplete or reordered clock trials')
    for p in (3,4):
        result['decisions'][p]=decision(need[2],need[p],result['workers'][2]['bytes'],result['workers'][p]['bytes'],
                                        times[2],times[p])
    with a.out.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','package','prompts','old','out'):parser.add_argument('--'+k,type=Path,required=True)
    audit(parser.parse_args())
