"""Offline replay of compact W6 phase observations and optional independent GPU activity."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from audit_compact_budget import bound,read,require
from audit_memory_envelope import packet_plan,RECEIPT_SHA
from harpq.chunk_codec import ChunkLayout
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.mistral_spec import PROJECTIONS
from harpq.model_phases import PHASES,activity_stats,decode_phases

PRIOR='0a9bcf6e2966e99ba0a0bd293eab8cb01f984c4ab26bcd70bcc448a275d61d91'


def inventory(catalog,ram_mib=1280):
    gpu=Counter();ram=Counter();n=Counter();ranking=[]
    for e in catalog['matrices']:
        layout=ChunkLayout(tuple(e['original_shape']),e['group_size'],e['total_stage_count'],e['chunk_tile_columns'])
        for c in layout.chunks():
            n[e['id']]+=3;ranking.append((-c.logical_bytes,e['id'],c.index))
    room=ram_mib<<20
    for i,(neg,name,_) in enumerate(sorted(ranking)):
        if i<1024:gpu[name]+=1;continue
        size=(-neg+63)//64*64
        if size<=room:ram[name]+=1;room-=size
    return n,gpu,ram


def host_report(path,order,inv,cold,digest,*,schema=1):
    d=read(path)
    require((d['schema'],d['clock'],d['library'],len(d['steps']))==(schema,'steady-host-ns',digest,5),'wrong phase capture')
    n,gpu,ram=inv;series=[]
    for i,rows in enumerate(d['steps']):
        require([r['matrix'] for r in rows]==order,'missing or reordered projections')
        times=Counter();counts=Counter()
        for r in rows:
            k=r['matrix']
            require(set(r['ns'])==set(r['counts'])==set(PHASES),'wrong phase names')
            ledger=dict(requests=n[k],chunks=n[k],ram_hits=ram[k] if i else 0,gpu_hits=gpu[k] if i else 0)
            decode_phases([r['native_ns'],*[r['ns'][p] for p in PHASES],*[r['counts'][p] for p in PHASES]],ledger,3)
            # Cold: selected RAM admissions. Warm: hits of exactly those same bases.
            require(r['counts']['ram_copy']==ram[k],'unexpected staged copies')
            times.update(r['ns']);counts.update(r['counts'])
        require(counts['compute_wait_finite']==cold['requests'],'wrong total compute count')
        series.append(dict(ns=dict(times),counts=dict(counts),native_ns=sum(times.values())))
    return series


def cuda_events(path,*,extra_kernels=None):
    labels={'ProgressiveGemvKernel':'gemv','CheckFinite':'finite'}
    if extra_kernels:labels.update(extra_kernels)
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        kinds={1:'h2d',2:'d2h',8:'d2d'}
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        c='CUPTI_ACTIVITY_KIND_';ident=set();events=[]
        for table in ('MEMCPY','KERNEL','MEMSET'):
            if table=='MEMSET' and c+table not in tables:continue
            ident.update(db.execute('SELECT DISTINCT deviceId,contextId,globalPid FROM '+c+table))
            if table=='MEMCPY':
                for lo,hi,k,size in db.execute('SELECT start,end,copyKind,bytes FROM '+c+table):
                    if k not in kinds:raise ValueError('unknown CUDA copy direction')
                    events.append((lo,hi,kinds[k],size))
            elif table=='KERNEL':
                for lo,hi,k in db.execute('SELECT start,end,value FROM '+c+table+' JOIN StringIds ON shortName=id'):
                    events.append((lo,hi,labels.get(k,'other_kernel'),0))
            else:
                events.extend((lo,hi,'memset',sz) for lo,hi,sz in db.execute('SELECT start,end,bytes FROM '+c+table))
        require(len(ident)==1,'not a one-device/context/process trace')
        return events


def run(a):
    prior=read(bound(a.prior,PRIOR))['mistral']['compactA']
    baseline=read(a.root/'compactA/native.json')
    require((baseline['logits'],baseline['occupied'])==(prior['logits'],prior['occupied']),'unbound baseline')
    full=a.root/'fixtures/full';r=read(bound(full/'receipt.json',RECEIPT_SHA))
    catalog=read(bound(full/'weights/manifest.json',r['manifest_sha256']))
    inv=inventory(catalog);order=[f'model.layers.{i}.{p}' for i in range(32) for p in PROJECTIONS]
    cold=packet_plan(catalog,256,1280,False,True)[0]
    warm=packet_plan(catalog,256,1280,True,True)[0]
    digest=sha256_file(a.diag);out={};scopes=set();last=0
    def trajectory(u,path):
        require(u['ids']==baseline['ids'] and u['receipt']==RECEIPT_SHA and u['steps']==[cold]+[warm]*4
                and u['occupied']==prior['occupied'] and u['kv_bytes']==19*262144 and u['logits']==prior['logits']
                and [v[1] for v in u['events']]==prior['tokens'],'different model, logits, KV or packet plan')
        bound(path/'logits.npy',prior['logits'])
    for name in ('phaseOnA','phaseOffA','phaseOffB','phaseOnB','phaseOffC','phaseOnC'):
        on=name.startswith('phaseOn');d=a.root/name;s=read(d/'scope.json');u=read(d/'native.json');trajectory(u,d)
        require((s['arm'],s['rc'],s['limit'],s['swap'],s['gpu_mib'],s['cache_mib'],s['ram_layout'],
                 s['cold_resident_pages'],s['events']['oom_kill'],s.get('phases',False),s['ids'])==
                ('harp',0,4<<30,0,2560,[256,1280],'compact',0,0,on,u['ids'])
                and s['file_pages']>0 and s['launch']>last and s['cgroup'] not in scopes,'bad independent envelope')
        scopes.add(s['cgroup']);bound(d/'stderr',s['stderr'])
        require(len(set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',
                   (d/'logs/server.log').read_text())))==1,'private MPS client missing')
        rows=[list(map(int,l.split())) for l in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        require(rows==u['events'] and s['cgroup'].endswith('.service'),'wrong clock origin')
        t=measured_intervals(rows,u['io'],u['probe'],s['launch']);last=rows[-1][-1]
        require(t['decode_read_bytes']==[warm['ssd_physical']]*3,'block I/O mismatch')
        data=dict(decode_ns=t['decode_ns'],prefill_ns=t['prefill_ns'],scope=sha256_file(d/'scope.json'))
        if on:
            step=host_report(d/'phases.json',order,inv,cold,digest)
            outside=[w-v['native_ns'] for w,v in zip(t['decode_ns'],step[2:],strict=True)]
            require(min(outside)>=0 and sum(v['native_ns'] for v in step[:2])<=t['prefill_ns'],'overlapping exclusive host windows')
            data.update(steps=step,outside_decode_ns=outside,raw=sha256_file(d/'phases.json'))
        else:require(not (d/'phases.json').exists(),'unexpected OFF instrumentation')
        out[name]=data
    report=dict(arms=out,logits=prior['logits'],warm=warm,timing_pairs=[['phaseOnA','phaseOffA'],['phaseOffC','phaseOnC']],
                excluded_pair='B: last diagnostic decode overlapped a separate CPU test; retain as correctness only')
    if a.device:
        d=a.device;u=read(d/'native.json');trajectory(u,d)
        require(u['probe'] is None and u['capture']=='uncapped-first-decode-forward' and
                u['library']==sha256_file(a.normal),'wrong device capture mode')
        report['device']=activity_stats(cuda_events(d/'warm.sqlite'),warm,224)
        report['device']['sqlite']=sha256_file(d/'warm.sqlite')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','diag','normal','device','output'):p.add_argument('--'+k,type=Path,required=k!='device')
    a=p.parse_args();result=run(a)
    with a.output.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    for name,d in result['arms'].items():print(name,[round(v/1e9,3) for v in d['decode_ns']])
    if 'device' in result:print(result['device'])
