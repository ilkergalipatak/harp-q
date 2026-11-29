"""CPU-only adjudication of all 16 clocks, independent score witnesses, traffic and warm profiles."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_anchor_confirmation import MANIFEST,GPU,check_table
from audit_anchor_decode import QUALITY
from audit_anchor_wire import CAL,FUSED
from harpq.anchor_decode_check import check_scores
from harpq.anchor_phase import ab_order,grade,summarize,optimistic_file_floor
from harpq.anchor_residency import choose_slots,sizes
from harpq.anchor_shared import SHARED
from harpq.anchor_wire import encode_request,score_events
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission


def audit(a):
    def read(p):return json.loads(p.read_bytes())
    def ensure(cond,msg):
        if not cond:raise ValueError(msg)
    def array(p,h,limit):return np.load(BytesIO(bound_bytes(p,h,limit)),allow_pickle=False)
    root=a.root;q=json.loads(bound_bytes(a.quality,QUALITY,65536));sha=q['tables']['chosen']
    idx=json.loads(bound_bytes(a.manifest,MANIFEST,1<<20))['matrices']
    t=bound_bytes(a.table,sha,224);plan=dict(zip(sorted(idx),t,strict=True))
    ensure(check_table(idx,t,4,1)==q['bill'] and q['verdict']['advance'],'quality placement')
    cal=array(a.cal,CAL,65536)
    ref=read(root/'oracle/result.json');verify_admission(GPU,ref['idle'])
    ensure((ref['table'],ref['quality'],ref['gpu'],ref['cal'])==(sha,QUALITY,GPU,CAL),'oracle provenance')
    oracle=[array(root/f'oracle/{r}.npy',ref['files'][r],3<<20) for r in (0,1)]
    tokens=[z[15:].argmax(1).tolist() for z in oracle]
    ensure(all(z.shape==(19,32000) for z in oracle),'reference scoring window')
    warm={2:[4508975104,4807000064],4:[2433875968,4807000064]}
    cold=[5475663872,5343543296];evidence={};phases={};scores={};pairs={};spans={};units=set();floors={}
    def trial(name,g,row,w,kind):
        f=root/name
        r=read(f/'raw.json');m=read(f/'model.json')
        verify_admission(GPU,r['idle'])
        req=encode_request(cal[row].tolist(),4,'common')
        ensure((r['panel'],r['row'],r['mode'],r['request'],r['gpu'],r['rc'])==(CAL,row,'common',req,GPU,0)
               and r['filesystem_cold_verified'] is False and r['client_vram_cap'] is None,'invalid WSL trial')
        scope=r['cgroup']
        ensure(scope not in units and scope.startswith('run-') and r['swap']==0 and 0<r['peak']<=r['limit']==g<<30
               and all(dict(l.split() for l in r['memory_events'].splitlines())[k]=='0' for k in ('max','oom','oom_kill')),
               'scope reused or envelope breached')
        units.add(scope);v=score_events(r['launch'],r['events'],req,'common')
        ensure(v==read(f/'scores.json') and v['tokens']==tokens[row] and v['stop']=='horizon'
               and sha256_file(f/'stderr')==r['stderr'],'wrong tokens or clock evidence')
        ensure([m[k] for k in ('quality','table','fused','manifest','shared_manifest','kv_bytes')]==
               [QUALITY,sha,FUSED,MANIFEST,SHARED,19*262144] and m['bills']==[cold]+[warm[g]]*3
               and m.get('auth_workers',1)==w,'wrong runtime/byte ledger')
        command=r['command']
        if kind!='profile':
            ensure('--auth-workers' in command and command[command.index('--auth-workers')+1]==str(w),'wrong arm')
        ensure(('instrumented_steps' in m)==('--profile-warm' in command)==(kind=='profile') and
               ('score_witness' in m)==('--score-evidence' in command)==(kind=='witness'),'measurement contamination')
        evidence[name]=dict(raw=sha256_file(f/'raw.json'),model=sha256_file(f/'model.json'),host_peak=r['peak'])
        return m,v,r
    for rep,g,row,workers in ab_order():
        pair={}
        for w in workers:
            name=f'r{rep}-g{g}-p{row}-w{w}'
            m,v,r=trial(name,g,row,w,'timing');pair[w]=(v['decode_ns'],v['ttft_ns'])
            spans[name]=(r['launch'],r['events'][-1][1])
        pairs[rep,g,row]=pair
    ordered=list(spans.values())
    ensure(all(x[1]<y[0] for x,y in zip(ordered,ordered[1:])),'overlapping or out-of-order trials')
    for g in (2,4):
        ram=(384 if g==2 else 2304)<<20
        slots=choose_slots(idx,plan,512<<20,ram)
        costs=[sizes(idx[n],depth)[::-1] for n,depth in plan.items()]
        floors[str(g)]=[optimistic_file_floor(costs,(512<<20)+ram),cold[1]-(512<<20)]
        ensure(all(v<=w for v,w in zip(floors[str(g)],warm[g])),'impossible bytes')
        calls=sum(d for n,d in plan.items() if n not in slots)
        frames=sum(d*(idx[n]['shape'][0]//128) for n,d in plan.items() if n not in slots)
        m,_,_=trial(f'profile-{g}',g,0,1,'profile')
        prof=[summarize(s['rows'],s['phases']['step_ns'],s['cuda_ns']) for s in m['instrumented_steps']]
        ensure(len(prof)==3 and prof==[s['phases'] for s in m['instrumented_steps']] and
               all(s['hash_calls']==s['read_calls']==calls and s['uploads']==197 for s in prof),'profile bill')
        phases[str(g)]=prof
        for row in (0,1):
            previous=None
            for w in (1,4):
                name=f'check-g{g}-p{row}-w{w}'
                m,_,_=trial(name,g,row,w,'witness');steps=m['score_witness']
                ensure(len(steps)==4,'incomplete score receipt')
                arrays=[];hashes=[];process=[]
                for i,s in enumerate(steps):
                    z=array(root/name/'logits'/f'{i}.npy',s['sha'],(2<<20)+4096)
                    ensure(z.shape==((16 if i==0 else 1),32000),'missing prompt/decode scores')
                    expected=(calls,frames,warm[g][0]) if i and w==4 else (0,0,0)
                    ensure((s['frame_calls'],s['frames'],s['frame_bytes'])==expected,'frame authentication coverage')
                    arrays.append(z);hashes.append(s['sha']);process.append(s['process_reads']-m['bills'][i][0])
                check=check_scores(np.concatenate(arrays),oracle[row])
                if previous is not None:ensure(previous==hashes,'optimization changed FP32 score bytes')
                previous=hashes
                scores[name]=dict(hashes=hashes,oracle=check,process_minus_direct=process)
    return dict(placement=sha,oracle=sha256_file(root/'oracle/result.json'),mechanism=grade(pairs),
                profiles=phases,scores=scores,evidence=evidence,relaxed_warm_byte_floors=floors,external_gate='not tested')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','quality','manifest','table','cal'):p.add_argument(k,type=Path)
    print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
