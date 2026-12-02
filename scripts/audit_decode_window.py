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
from harpq.sidecar_admission import repair_decision

OLD='074650243ac418f1a1a86c906167b11af84922878a8bda19d3e5bf672ab1fef2'
ROW32='5a0f537327297101e5de32da693db134caba5ccfbb533e3f58c797ed4580ce19'
STEPS=(0,16,17,18,19)


def require(ok,msg):
    if not ok:raise ValueError(msg)


def _audit_scores(root,prior,pins,gold_pin,*,early,donor):
    old=read(prior/'result.json',donor,8<<20);ref=arrays(prior,old)
    scopes=set();result={};healthy=None
    cases=['early','repair'][:len(pins)] if early else ['healthy','missing','corrupt']
    if early:require(1<=len(pins)<=2,'wrong early panel')
    original_gap=None
    for case,bank,pin in zip(cases,['early-bank']*len(cases) if early else ['installed','partial','damaged'],pins,strict=True):
        missing=case in ('missing','early','repair');layer=0 if early else 31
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
            for offset in range(count):check_queue(a['up'][pos+offset],position_queue(s['up'],32,count,offset))
            if pos==0:
                require(s['groups']==prior_step['groups'] and s['staging']==prior_step['staging'] and not s['down'],'prefill drift')
                continue
            tickets(s['tickets'],*s['bounds']);layer_bills=[]
            require(len(s['native'])==len(s['down'])==32,'incomplete layers')
            for i,(route,bill,op) in enumerate(zip(a['down'][pos],s['down'],s['native'],strict=True)):
                spans=ranges(sorted(route.tolist()));gap=missing and pos in (17,18) and i==layer
                if gap:require(op is None and bill==[0,0,0],'absent file touched')
                else:
                    check_bill(op,spans,64)
                    require(bill==[len(spans)+1,7352320,7344128],'wrong selected bytes')
                layer_bills.append(bill)
            bills.append([sum(v[k] for v in layer_bills) for k in (1,2)])
        require(wanted==got,'client emitted a different score or incomplete step')
        if case=='healthy':healthy=got
        ent=dict(emitted=[v[1] for v in got],kv_lengths=[s['kv'] for s in r['steps']],down_file_h2d=bills)
        if missing:
            with np.load(BytesIO(bound_bytes(p/'gap.npz',r['gap'],1<<20)),allow_pickle=False) as z:
                require(set(z.files)=={f'{k}{s}_{layer}' for k in 'xy' for s in (17,18)},'wrong absent layer')
                x,y=(np.stack([z[f'{k}{s}_{layer}'] for s in (17,18)]) for k in 'xy')
            gold=np.load(BytesIO(bound_bytes(root/'gold.npy',gold_pin,1<<20)),allow_pickle=False)
            require(x.shape==(2,14336) and y.shape==gold.shape==(2,4096) and x.dtype==y.dtype==np.float32
                    and gold.dtype==np.float64 and np.isfinite(x).all() and np.isfinite(gold).all()
                    and np.allclose(y,gold,rtol=.0002,atol=.0002),'wrong lower-only outputs')
            same=r['inputs']==old['inputs'][:20];recovered=logits[19].tobytes()==ref['logits'][19].tobytes()
            require(early or not same or recovered,'last-layer score failed to rejoin on the same input')
            ent.update(local_max_abs=np.abs(y-gold).max(axis=1).tolist(),same_history=same,
                       restored_scores_identical=recovered,
                       affected_max_logit_abs=np.max(abs(logits[17:19]-ref['logits'][17:19]),axis=1).tolist())
            if early:
                v=logits[19].astype('f8')-ref['logits'][19]
                ent.update(restored_rms=float(np.sqrt(np.mean(v*v))),restored_max_abs=float(np.abs(v).max()),
                           restored_changed_scores=int((v!=0).sum()))
            if case=='early':
                require('repair' not in r and 'repair_steps' not in r,'unexpected repair')
                original_gap=(r,a)
            if case=='repair':
                er,ea=original_gap
                require(er['gap']==r['gap'] and r['inputs']==er['inputs'] and same and er['predictions'][:19]==pred[:19]
                        and not result['early']['restored_scores_identical'] and recovered
                        and all(a[k][:19].tobytes()==ea[k][:19].tobytes() for k in a)
                        and all(a[k][19].tobytes()==ref[k][19].tobytes() for k in a)
                        and r['cropped']==[19,17,64],'invalid repair preconditions or restored state')
                extra=[]
                with np.load(BytesIO(bound_bytes(p/'repair.npz',r['repair'],2<<20)),allow_pickle=False) as z:
                    require(set(z.files)=={k+str(t) for k in a for t in (17,18)},'incomplete replay')
                    for t,s in zip((17,18),r['repair_steps'],strict=True):
                        target=old['steps'][t-15]
                        require((s['start'],s['count'],s['kv'])==(t,1,t+1) and s['row']==8192 and
                                all(s[k]==target[k] for k in ('base','sources','down')) and
                                all(z[k+str(t)].dtype==ref[k].dtype and z[k+str(t)].shape==ref[k][t:t+1].shape
                                    and z[k+str(t)].tobytes()==ref[k][t:t+1].tobytes()
                                    for k in a),'replayed score, rank or base traffic changed')
                        tickets(s['tickets'],*s['bounds'])
                        f,h,_=check_queue(z['up'+str(t)][0],position_queue(s['up'],32,1,0))
                        f+=s['row'];h+=s['row']
                        for _,_,rf,rh in s['base']:f+=rf;h+=rh
                        for route,bill,op in zip(z['down'+str(t)][0],s['down'],s['native'],strict=True):
                            spans=ranges(sorted(route.tolist()));check_bill(op,spans,64)
                            require(bill==[len(spans)+1,7352320,7344128],'wrong repair bill')
                            f+=bill[1];h+=bill[2]
                        extra.append([f,h])
                ent['extra_file_h2d']=extra
        result[case]=ent
    return result


def audit(root,prior,pins,gold_pin,*,early=False,row=0):
    result=_audit_scores(root,prior,pins,gold_pin,early=early,donor={0:OLD,32:ROW32}[row])
    if early and row==32:
        e=result['early'];e['next']=repair_decision(e['same_history'],e['restored_scores_identical'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('pins',nargs='+');p.add_argument('gold_pin');p.add_argument('--early',action='store_true')
    p.add_argument('--row',type=int,choices=(0,32),default=0);a=p.parse_args()
    print(json.dumps(audit(a.root,a.prior,a.pins,a.gold_pin,early=a.early,row=a.row),sort_keys=True,allow_nan=False))
