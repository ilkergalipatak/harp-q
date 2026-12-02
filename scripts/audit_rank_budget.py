"""Portable replay of both host envelopes and the fixed-horizon greedy crossover."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit_fallback_decode_queue import WARM, arrays, check_bill, ranges
from audit_fallback_history import (
    GPU, MANIFEST, PROJECTIONS, admission_limits, check_queue, choose_slots, depth,
    position_queue, read, sizes, verify_admission,
)
from harpq.rank_budget import FREE
from harpq.rank_overlap_clock import tickets


FIT = {'E': ('decode-queue', '0fecdd7eee38c7654f12b6d3ea610939203d53b1d29126daec94683374a970c5'),
       'F': ('decode-full', 'b936d9c52e99b4e5d9e07f19b1927a89f68082751b37c9d71d5ac8aa1031642c')}
DONOR = {0: '4c13453cef87cfdf366e4e8a6a64c447227e40e6cbaef714b50414400050f3bd',
         32: '8064e4456501753c30dc7854fc9815661d32f9249d7c209101ec220e1fb22add'}
ORDERS = {0: ('2Q','2E','4E','4Q'), 32: ('4Q','4E','2E','2Q')}
EXPECTED = {(2,False):WARM['learned'], (2,True):WARM['full'],
            (4,False):[1957568512,4047249408], (4,True):[2196250624,4281999360]}
NAMES = [f'model.layers.{i}.{n}' for i in range(32) for n in PROJECTIONS]


def validate_arrays(raw, donor, length, matching, full):
    for key, (tail, dtype) in {'logits':((32000,),np.float32), 'up':((32,472),np.uint16),
                               'down':((32,0 if full else 112),np.uint16)}.items():
        x,y=raw[key],donor[key][:matching]
        if (x.shape!=(length,*tail) or x.dtype!=dtype or y.shape!=x[:matching].shape
                or y.dtype!=x.dtype or x[:matching].tobytes()!=y.tobytes()):
            raise ValueError('shape, dtype or content mismatch: '+key)
    if not np.isfinite(raw['logits']).all():raise ValueError('nonfinite logits')


def reprice(record, raw, ref, index, gib, early, full):
    gpu,ram,cap=admission_limits(gib)
    plan={n:depth(n,full=full) for n in index}
    slots=choose_slots(index,plan,gpu-(8<<20),ram-(8<<20))
    pools={tier:sum(size for t,_,size in slots.values() if t==tier) for tier in ('gpu','ram')}
    verify_admission(GPU,record['idle'])
    if (record['gpu']!=GPU or any(record[k]!=ref[k] for k in
        ('boot','gpu','kernel','catalog','table','ring','table_h2d','shared_file','shared_device'))
        or (record['host_limit'],record['swap_limit'],record['allocator_limit'])!=(gib<<30,0,cap)
        or not 0<record['host_peak']<=gib<<30 or not 0<record['peak']<=cap
        or any(record['events'][k]!='0' for k in ('oom','oom_kill'))
        or record['slots']!={n:list(s) for n,s in slots.items()} or record['pool']!=pools
        or (record.get('rank_schedule'),record.get('rank_pinned_bytes'))!=
           (('same-input-before-base',896) if early else (None,None))):
        raise ValueError('wrong worker, budget or placement')
    length=len(record['inputs']); bills=[]; wall=[]; ready=cqes=0; end=record['begin']
    for t,st in zip([0,*range(16,length)],record['steps'],strict=True):
        c=1 if t else 16; f=h=st['row']
        if ((st['start'],st['count'],st['kv'],f)!=(t,c,t+c,c*8192) or st['ns']<=0 or st['guest']<0
                or [r[0] for r in st['base']]!=NAMES or 'projection_clock' in st):
            raise ValueError('bad forward receipt')
        for (n,d,rf,rh),tier in zip(st['base'],st['sources'],strict=True):
            nf,nh=sizes(index[n],plan[n]); want=slots.get(n,('disk',))[0] if t else 'disk'
            if (tier,d,rf,rh)!=(want,plan[n],nf*(want=='disk'),nh*(want!='gpu')):
                raise ValueError('bad residency charge')
            f+=rf;h+=rh
        for j in range(c):
            rf,rh,_=check_queue(raw['up'][t+j],position_queue(st['up'],32,c,j));f+=rf;h+=rh
        if full:
            if st['down'] or 'native' in st or 'phases' in st or 'groups' in st:raise ValueError('extra residual')
        elif not t:
            # The entire prompt, including its independent route arrays, matches a sealed donor.
            donor=ref['steps'][0]
            if st['down'] or st['groups']!=donor['groups'] or st['staging']!=donor['staging']:
                raise ValueError('prompt union drift')
            for group in st['groups']:
                f+=sum(sz for _,sz in group['reads']);h+=sum(sz for _,_,sz in group['copies'])
        else:
            phased=record['arm'] not in (FREE,'dev-learned')
            native=[v[4] for v in st['phases']] if phased else st['native']
            for layer,(route,bill,rec) in enumerate(zip(raw['down'][t],st['down'],native,strict=True)):
                spans=ranges(sorted(route.tolist()));check_bill(rec,spans,64);cqes+=rec['cqes']
                if bill!=[1+len(spans),12288+112*65536,4096+112*65536]:raise ValueError('wrong down charge')
                if phased and st['phases'][layer][0]!=layer:raise ValueError('bad phase order')
                f+=bill[1];h+=bill[2]
        if t and [f,h]!=EXPECTED[gib,full]:raise ValueError('warm byte prediction failed')
        if early and t:
            lo,hi=st['bounds']
            if not end<=lo<hi<=record['end'] or hi-lo!=st['ns']:raise ValueError('rank timing')
            ready+=tickets(st['tickets'],lo,hi)[0];end=hi
        elif 'tickets' in st or 'bounds' in st:raise ValueError('unexpected early schedule')
        bills.append([f,h]);wall.append(st['ns']/1e6)
    return dict(prompt_file_h2d=bills[0],warm_file_h2d=bills[1],pool=pools,host_peak=record['host_peak'],
                reserved_peak=record['peak'],ready=ready,body_cqes=cqes,prompt_ms=wall[0],
                decode_ms=wall[1:],mean_ms=float(np.mean(wall[3:])),p95_ms=float(np.percentile(wall[3:],95)))


def audit(root, controls, manifest, pins, free=False):
    idx=read(manifest,MANIFEST)['matrices']; reports={};sequences={};scopes=set();last=0;boot=None
    plan=([(f'r{row}-{tag}',FREE,int(tag[0]),tag[1],row) for row,tags in ORDERS.items() for tag in tags]
          if free else [(f'fit-{tag}',FIT[tag][0],4,tag,None) for tag in FIT])
    for (key,mode,g,tag,row),pin in zip(plan,pins,strict=True):
        folder=root/key/mode; r=read(folder/'result.json',pin,16<<20); a=arrays(folder,r)
        base=controls/(f'row-{row}/dev-learned' if free else 'b1/'+mode)
        donor=read(base/'result.json',DONOR[row] if free else FIT[tag][1],16<<20); w=arrays(base,donor)
        length=64 if free else 24
        if (r['arm']!=mode or r['scope'] in scopes or not last<r['begin']<r['end'] or
                boot not in (None,r['boot']) or not r['scope'].startswith('run-')):
            raise ValueError('scope, order or arm')
        last=r['end'];boot=r['boot'];scopes.add(r['scope'])
        validate_arrays(a,w,length,16 if free else length,tag=='F')
        pred=a['logits'].argmax(1).tolist()
        if (r['predictions']!=pred or r['inputs']!=(donor['inputs'][:16]+pred[15:-1] if free else donor['inputs'])):
            raise ValueError('incorrect decode continuation')
        if free:
            if row in sequences:validate_arrays(a,sequences[row],64,64,False)
            else:sequences[row]=a
        results=reprice(r,a,donor,idx,g,tag=='E',tag=='F')
        if free:
            continuation=pred[15:63]
            results['first_eos_step']=next((j for j,v in enumerate(continuation,1) if v==2),None)
            results['distinct_continuation_ids']=len(set(continuation))
        reports[key]=dict(**results,result_sha=pin,output_sha=r['out'])
    pairs={}
    if free:
        for row in ORDERS:
            for g in (2,4):
                q,e=(reports[f'r{row}-{g}{tag}'] for tag in 'QE')
                pairs[f'r{row}-{g}']={k:100*(e[k]/q[k]-1) for k in ('mean_ms','p95_ms')}
    return dict(cells=reports,early_vs_queue_pct=pairs,
                passed_clock=(all(v<=-5 for pair in pairs.values() for v in pair.values()) if free else None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','controls','manifest'):p.add_argument(name,type=Path)
    p.add_argument('--free',action='store_true');p.add_argument('pins',nargs='+')
    args=p.parse_args()
    print(json.dumps(audit(args.root,args.controls,args.manifest,args.pins,args.free),sort_keys=True,allow_nan=False))
