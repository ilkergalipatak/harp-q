"""Independent portable replay of whole-token clocks, exclusive spans and actual SQE/CQE extents."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_live_funded import check
from audit_v4_reuse_physical import stats,HOT
from harpq.channel_bands import LEAF
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

BASE={2:'608a421ec5bd406b39da0c452670a859c75b5be20eb9a3cbb95a5441ea96718e',
      4:'f66ee1c8dd9c985dc2ebacd0b888432413a2893ac5db777331e430a8d139bc84'}
PROFILE=('profile-a','control-a','control-b','profile-b')
COMPARE=('ring-a','serial-a','serial-b','ring-b')


def expected(routes,hot):
    seen=set();out=[]
    for groups in routes:
        pos=[]
        for ix,(i,role,rank,hits,bill,payload,_,fault) in enumerate(groups):
            d=int(role=='down');check(i==ix//2 and d==ix%2 and not fault,'invalid frozen route')
            req=[];h=0
            for j,k in enumerate(rank):
                need=[]
                for t in range(1+int(d and j<12)):
                    key=3*(112*i+k)+d+t
                    if key not in seen:need.append(4*k+d+t)
                    else:h+=1
                    if hot[key]:seen.add(key)
                if need:req.append([need[0]*LEAF,len(need)*LEAF,len(need)*LEAF])
            check(sum(x[1] for x in req)==bill and h==hits,'incorrect archived hit charge')
            pos.append(sorted(req))
        out.append(pos)
    return out


def reduce_profile(step,requests,ring):
    v=step['profile'];ns=v['ns'];calls=v['calls'];streams=v['cuda_ms']
    rd=sum(map(len,requests))
    io=(dict(queue_prepare=64,queue_submit_wait=sum(bool(r) for r in requests)) if ring else
        dict(optional_io_other=rd,optional_preadv=rd))
    check(calls==dict(**io,verify_cache=2560,pack=64,parent_prepare=192,parent_upload=64,
                     child_upload=64,host_gate=32),'unexpected call count')
    check(set(ns)==set(calls)|{'other'} and sum(ns.values())==step['ns'] and min(ns.values())>0,'bad wall partition')
    check(set(streams)=={'attention','ffn'} and [len(streams[k]) for k in ('attention','ffn')]==[128,64] and
          all(np.isfinite(ms) and ms>0 for vv in streams.values() for ms in vv),'invalid asynchronous intervals')
    return ns,{k:sum(vv) for k,vv in streams.items()}


def audit(root,prior,profile_only=False):
    scopes=set();cells={};hot=prior/'reuse-hot.bool';check(sha256_file(hot)==HOT,'wrong A static map')
    hot=np.fromfile(hot,dtype='?')
    for g in (4,2):
        bp=prior/f'reuse-repeat-{g}-1/data/result.json';check(sha256_file(bp)==BASE[g],'wrong live control')
        old=json.loads(bp.read_text());requests=expected(old['traces'],hot)
        extra=('queue-profile-a','queue-profile-b') if g==4 and not profile_only else ()
        for tag in ((PROFILE if g==4 else ())+(() if profile_only else COMPARE)+extra):
            path=root/f'reuse-{tag}-{g}-1/data';o=json.loads((path/'result.json').read_text())
            check(o['scope'] not in scopes|{old['scope']} and o['scope'].startswith('run-'),'repeat scope')
            scopes.add(o['scope']);verify_admission(o['gpu'],o['idle'])
            check(all(o[k]==old[k] for k in ('gpu','scores','traces','kernel','pool','hot','ids','bank','frame_bytes',
                      'cap','gib','cache','index_bytes')) and sha256_file(path/'scores.npy')==old['scores'],'graph drift')
            ev=dict(v.split() for v in o['events'].splitlines())
            check(ev['oom']==ev['oom_kill']=='0' and 0<o['host_peak']<=g<<30 and 0<o['reserved']<=o['cap'],'envelope')
            q=[];zs=[];dev=[];rings=[]
            for pos,(step,base,req) in enumerate(zip(o['steps'],old['steps'],requests,strict=True)):
                check(all(step[k]==base[k] for k in ('parents','valid','gate_calls')) and step['ns']>0,'execution mismatch')
                if pos>=16:
                    check(step['proc']==base['proc'],'unexplained guest read bytes')
                    q.append(step['ns'])
                ring=tag.startswith(('ring','queue-'))
                check(('profile' in step)==(pos>=16 and 'profile' in tag) and
                      ('ring' in step)==ring,'missing or unexpected instrumentation')
                if 'profile' in step:
                    a,b=reduce_profile(step,req,ring);zs.append(a);dev.append(b)
                if 'ring' in step:
                    bills=[]
                    for (bill,pin,bad),reads in zip(step['ring'],req,strict=True):
                        submits,peak,sq,wait,cq,size=bill
                        check(not bad and sq==cq==len(reads) and size==sum(x[1] for x in reads) and
                              0<=submits<=sq and 0<=peak<=sq and bool(sq)==bool(peak)==bool(submits)
                              and wait>=0 and pin==sha256(np.array(reads,'<u8').tobytes()).hexdigest(),'SQE/CQE mismatch')
                        bills.append(bill)
                    if pos>=16:rings.append(bills)
            row=dict(ms=stats(q),host_peak=o['host_peak'],reserved=o['reserved'],
                     mean_guest=float(np.mean([s['proc'] for s in o['steps'][16:]])))
            if zs:
                row['wall_ms']={k:sum(z[k] for z in zs)/6e6 for k in zs[0]}
                row['stream_ms']={k:sum(z[k] for z in dev)/6 for k in dev[0]}
            if rings:
                arr=np.array(rings)
                row.update(mean_ranges=float(arr[:,:,2].sum(1).mean()),mean_submits=float(arr[:,:,0].sum(1).mean()),
                           max_batch=int(arr[:,:,1].max()))
            cells[f'{tag}-{g}']=row
    diffs={}
    if not profile_only:
        for g in (2,4):
            for w in ('a','b'):
                diffs[f'{w}-{g}']=(1-np.array(cells[f'ring-{w}-{g}']['ms'])/cells[f'serial-{w}-{g}']['ms']).tolist()
    return dict(cells=cells,reductions=diffs,pass_clock=bool(diffs and all(min(v)>=.10 for v in diffs.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--profile-only',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    raw=json.dumps(audit(a.root,a.prior,a.profile_only),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
