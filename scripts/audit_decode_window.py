"""Portable replay of live-client emissions, final-stage extents, and local FP64 witnesses."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_fallback_decode_queue import arrays,check_bill,ranges
from audit_fallback_history import GPU,admission_limits,bound_bytes,check_queue,position_queue,read,verify_admission
from harpq.rank_budget import FREE
from harpq.rank_overlap_clock import tickets

OLD='074650243ac418f1a1a86c906167b11af84922878a8bda19d3e5bf672ab1fef2'
STEPS=(0,16,17,18,19)


def require(ok,msg):
    if not ok:raise ValueError(msg)


def audit(root,prior,pins,gold_pin):
    old=read(prior/'result.json',OLD,8<<20);ref=arrays(prior,old)
    scopes=set();result={};healthy=None
    for case,bank,pin in zip(('healthy','missing','corrupt'),('installed','partial','damaged'),pins,strict=True):
        loc=root/case;p=loc/FREE;c=read(loc/'client.json',pin)
        log=bound_bytes(loc/'client.log',c['log'],1<<20).splitlines()
        got=[]
        for line in log:
            if line.startswith(b'HARPQ_DECODE_ID '):
                _,pos,tok,kv,h=line.decode('ascii').split();got.append([int(pos),int(tok),int(kv),h])
        require((c['case'],c['bank'],c['tokens'])==(case,bank,got),'wrong client evidence')
        if case=='corrupt':
            require(c['rc']!=0 and c['result'] is None and not (p/'result.json').exists()
                    and got==healthy[:2] and any(b'incorrect selected band bytes' in l for l in log),'bad containment')
            result[case]=dict(valid_emissions=len(got),rejected_position=17);continue
        r=read(p/'result.json',c['result'],8<<20);a=arrays(p,r);verify_admission(GPU,r['idle'])
        require(not c['rc'] and r['arm']==FREE and r['gpu']==GPU and r['scope'].startswith('run-') and r['scope'] not in scopes
                and (r['host_limit'],r['swap_limit'],r['allocator_limit'])==(2<<30,0,admission_limits(2)[2])
                and 0<r['host_peak']<=2<<30 and 0<r['peak']<=r['allocator_limit'] and all(r['events'][k]=='0' for k in ('oom','oom_kill'))
                and all(r[k]==old[k] for k in ('boot','slots','pool','table','catalog','kernel','ring','shared_device','shared_file',
                                                'rank_schedule','rank_pinned_bytes','table_h2d')),'wrong scope or model')
        scopes.add(r['scope']);match=20 if case=='healthy' else 17
        for k in ref:
            v=a[k];w=ref[k][:20];require(v.shape==w.shape and v.dtype==w.dtype and v[:match].tobytes()==w[:match].tobytes(),
                                         'prior numerical mismatch: '+k)
        logits=a['logits'];pred=logits.argmax(1).tolist()
        require(np.isfinite(logits).all() and r['predictions']==pred and r['inputs']==old['inputs'][:16]+pred[15:19],
                'not the actual greedy history')
        wanted=[];bills=[]
        for j,(pos,s) in enumerate(zip(STEPS,r['steps'],strict=True)):
            count=16 if pos==0 else 1;prior_step=old['steps'][j]
            wanted.append([pos,pred[pos+count-1],pos+count,sha256(logits[pos:pos+count].tobytes()).hexdigest()])
            require((s['start'],s['count'],s['kv'],s['row'])==(pos,count,pos+count,8192*count)
                    and s['base']==prior_step['base'] and s['sources']==prior_step['sources'],'KV/parent charge')
            for row in range(count):check_queue(a['up'][pos+row],position_queue(s['up'],32,count,row))
            if pos==0:
                require(s['groups']==prior_step['groups'] and s['staging']==prior_step['staging'] and not s['down'],'prefill drift')
                continue
            tickets(s['tickets'],*s['bounds']);layer_bills=[]
            require(len(s['native'])==len(s['down'])==32,'incomplete layers')
            for i,(route,bill,op) in enumerate(zip(a['down'][pos],s['down'],s['native'],strict=True)):
                spans=ranges(sorted(route.tolist()));gap=case=='missing' and pos in (17,18) and i==31
                if gap:require(op is None and bill==[0,0,0],'absent file touched')
                else:
                    check_bill(op,spans,64)
                    require(bill==[len(spans)+1,7352320,7344128],'wrong selected bytes')
                layer_bills.append(bill)
            bills.append([sum(v[k] for v in layer_bills) for k in (1,2)])
        require(wanted==got,'client emitted a different score or incomplete step')
        if case=='healthy':healthy=got
        ent=dict(emitted=[v[1] for v in got],kv_lengths=[s['kv'] for s in r['steps']],down_file_h2d=bills)
        if case=='missing':
            with np.load(BytesIO(bound_bytes(p/'gap.npz',r['gap'],1<<20)),allow_pickle=False) as z:
                require(set(z.files)=={k+str(s)+'_31' for k in 'xy' for s in (17,18)},'wrong absent layer')
                x,y=(np.stack([z[k+str(s)+'_31'] for s in (17,18)]) for k in 'xy')
            gold=np.load(BytesIO(bound_bytes(root/'gold.npy',gold_pin,1<<20)),allow_pickle=False)
            require(x.shape==(2,14336) and y.shape==gold.shape==(2,4096) and x.dtype==y.dtype==np.float32
                    and gold.dtype==np.float64 and np.isfinite(x).all() and np.isfinite(gold).all()
                    and np.allclose(y,gold,rtol=.0002,atol=.0002),'wrong lower-only outputs')
            same=r['inputs']==old['inputs'][:20];recovered=logits[19].tobytes()==ref['logits'][19].tobytes()
            require(not same or recovered,'last-layer score failed to rejoin on the same input')
            ent.update(local_max_abs=np.abs(y-gold).max(axis=1).tolist(),same_history=same,
                       restored_scores_identical=recovered,
                       affected_max_logit_abs=np.max(abs(logits[17:19]-ref['logits'][17:19]),axis=1).tolist())
        result[case]=ent
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('pins',nargs=3);p.add_argument('gold_pin');a=p.parse_args()
    print(json.dumps(audit(a.root,a.prior,a.pins,a.gold_pin),sort_keys=True,allow_nan=False))
