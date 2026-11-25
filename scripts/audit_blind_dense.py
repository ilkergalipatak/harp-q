"""Audit all 36 immutable cold scopes. No timing from a partial panel becomes an aggregate."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
from audit_memory_envelope import bound,read,packet_plan
from budget_scope import save
from harpq.blind_dense import PROTOCOL,PROMPTS,prompt_at,run_name,schedule,summarize
from harpq.confirmation import paired_scores
from harpq.cross_engine import DRIVER,control_witness
from harpq.demand_witness import weight_traffic
from harpq.history_lookup import committed_groups
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.repaired_envelope import PACKAGE,CONTROL,DEMAND_TABLE
from score_llama_control import GGUF
from sustained_auth import LIBS


def require(b,msg):
    if not b:raise ValueError(msg)


def audit(a):
    bound(a.inputs/'protocol.json',PROTOCOL)
    ids=np.load(bound(a.inputs/'prompts.npy',PROMPTS),allow_pickle=False)
    full=a.harp/'fixtures/full';w=full/'weights'
    catalog=read(bound(w/'manifest.json',read(bound(full/'receipt.json',PACKAGE))['manifest_sha256']))
    bound(w/'demand.sha256',DEMAND_TABLE);bound(a.control,DRIVER)
    gguf=bound(a.gguf/'fixtures/q4.gguf',GGUF)
    for root in (a.harp,a.gguf):bound(root/'prefix-control',CONTROL)
    pages=lambda paths:sum((p.stat().st_size+4095)//4096 for p in paths if p.is_file())
    model_pages={'q4':pages([gguf]),'harp':pages(full.rglob('*'))}
    @lru_cache(None)
    def plan(h,warm,p):return packet_plan(catalog,256,256 if h==2 else 1280,warm,True,stages=p)[0]
    runs={};last=0;seen=set();pairs={'2':{},'4':{}}
    for i,h,k in schedule():
        label=run_name(i,h,k);native=k!='q4';arm='harp' if native else 'q4'
        d=(a.harp if native else a.gguf)/label;prompt=prompt_at(ids,i)
        require(read(a.ledger/(label+'.start'))==dict(row=i,host=h,lane=k),'wrong registration')
        rc=read(a.ledger/(label+'.end'))['rc']
        if rc:
            runs[label]=dict(failure=True,rc=rc)
            if (d/'scope.json').exists():
                fail=read(d/'scope.json');require(fail['rc']!=0,'unexpected process failure outside model')
                runs[label].update(worker_rc=fail['rc'],events=fail['events'],scope=sha256_file(d/'scope.json'))
            continue
        s=read(d/'scope.json')
        ram=256 if h==2 else 1280
        expected=dict(arm=arm,ids=prompt,blind_row=i,prompt_file=PROMPTS,repaired_study=PACKAGE,
                      fixture_control=CONTROL,host_gib=h,gpu_mib=2560,limit=h<<30,swap=0,rc=0,
                      file_pages=model_pages[arm],cold_resident_pages=0,sustained=True,
                      cache_mib=[256,ram] if native else None)
        expected.update(dict(arm='harp',aligned_read_budget_bytes=4<<30,sources='extent',ram_layout='compact',
                             auth_workers='helper',opening='demand') if native else dict(control_sha256=DRIVER))
        require(all(s.get(key)==v for key,v in expected.items()) and not s.get('phases') and
                s.get('history_verify',False)==(k=='verify') and s['cgroup'].endswith('.service') and
                s['cgroup'] not in seen and 0<s['peak']<=h<<30 and s['events']['oom']==s['events']['oom_kill']==0
                and s['launch']>last,'wrong order, memory cap, scope or arm')
        seen.add(s['cgroup'])
        log=d/'logs/server.log';clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',log.read_text()))
        require(len(clients)==1,'missing distinct MPS client')
        err=bound(d/'stderr',s['stderr']).read_text()
        events=[list(map(int,line.split())) for line in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        if native:
            u=read(d/'native.json');probe,io=u['probe'],u['io']
            require(u['ids']==prompt and u['events']==events and u['receipt']==PACKAGE and
                    u['library']==LIBS['helper'] and u['opening']=='demand' and u['sustained'] and
                    u['source_mode']=='--extent-sources' and u['pack_hash_backend']=='openssl','wrong native worker')
        else:probe,io=control_witness(k,err)
        t=measured_intervals(events,io,probe,s['launch'],sustained=True);last=events[-1][-1]
        row=dict(**t,peak=s['peak'],scope=sha256_file(d/'scope.json'),mps=sha256_file(log));runs[label]=row
        if native:
            n=len(events);tokens=t['tokens']
            if k=='verify':
                trace=u['verification'];widths,positions=committed_groups(prompt,tokens,trace,32)
            else:
                require('verification' not in u,'unexpected verification');trace=[]
                widths=[1]*(n-1);positions=list(range(17,16+n))
            cols=[8,8,*widths];prefix=[]
            require(u['kv_trace']==[p*262144 for p in [8,16,*positions]] and u['kv_bytes']==(15+n)*262144
                    and len(u['occupancy'])==len(cols) and all(z==u['occupied'] for z in u['occupancy']),
                    'invalid GPU KV or changing weight retention')
            for j,(width,c,b,st) in enumerate(zip(cols,u['steps'],u['block_reads'],u['read_steps'],strict=True)):
                quotes=[plan(h,j>0,p)['ssd_physical'] for p in range(1,5)]
                p=3 if h==4 and j else 2
                require(quotes[p-1]<=4<<30 and (p==3 or quotes[2]>4<<30) and c==plan(h,j>0,p) and
                        b>=c['ssd_physical'] and st==dict(columns=width,phase='decode' if j>=2 else 'prompt',
                        members=[0],prefix=p,quotes=quotes,charged=quotes[p-1],completed=quotes[p-1],
                        fallback_projections=0),'different prefix, physical packet plan or GPU transfer')
                prefix.append(p)
            require(len(u['parallel_auth_groups'])==len(cols) and
                    all(a<b for a,b in zip([0]+u['parallel_auth_groups'][:-1],u['parallel_auth_groups'])),
                    'no parallel authentication')
            row.update(decode_passes=len(widths),proposed=sum(len(z['draft']) for z in trace),
                       accepted=sum(z['accepted'] for z in trace),prefix=prefix,traffic=weight_traffic(u['steps']),
                       block_bytes=sum(u['block_reads']),native=sha256_file(d/'native.json'),logits=u['logits'])
    for h in (2,4):
        for i in range(6):
            rr={k:runs[run_name(i,h,k)] for k in ('serial','verify','q4')}
            bad=[k for k,v in rr.items() if v.get('failure')]
            if bad:pairs[str(h)][str(i)]=dict(failure=bad);continue
            def logits(k):
                d=a.harp/run_name(i,h,k)
                return np.load(bound(d/'logits.npy',rr[k]['logits']),mmap_mode='r',allow_pickle=False)
            comp=paired_scores(rr['serial']['tokens'],rr['verify']['tokens'],logits('serial'),logits('verify'))
            pairs[str(h)][str(i)]=dict(**rr,equal=comp['equal'],scores=comp)
    return dict(protocol=PROTOCOL,prompts=PROMPTS,gguf=GGUF,control=DRIVER,runs=runs,
                pairs={h:{i:{k:v for k,v in row.items() if k in ('scores','equal','failure')} for i,row in allrows.items()}
                       for h,allrows in pairs.items()},budgets={h:summarize(rows) for h,rows in pairs.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('harp','gguf','inputs','control','ledger','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();save(a.out,audit(a))
