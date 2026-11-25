"""Cold AB/BA Mistral pilot: shared packets, distinct autoregressive histories."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from audit_compact_budget import read,bound,scored,require
from audit_memory_envelope import packet_plan,IDS_SHA,RECEIPT_SHA
from audit_model_phases import inventory
from harpq.cohort_evidence import lane_errors,round_timings
from harpq.integrity import sha256_file
from harpq.stage_source import opening_count


def audit(a):
    b=a.root;full=b/'fixtures/full'
    ids=np.load(bound(a.ids,IDS_SHA),allow_pickle=False)[:2,:16].tolist()
    receipt=read(bound(full/'receipt.json',RECEIPT_SHA))
    cat=read(bound(full/'weights/manifest.json',receipt['manifest_sha256']))
    inv=inventory(cat)
    cold,_=packet_plan(cat,256,1280,False,True)
    warm,used=packet_plan(cat,256,1280,True,True)
    opens=[opening_count(inv,hit,'stage') for hit in (False,True)]
    pages=sum((f.stat().st_size+4095)//4096 for f in full.rglob('*') if f.is_file())
    digest=sha256_file(a.library)
    o=read(a.oracle/'report.json')
    require(o['ids']==ids and o['receipt']==RECEIPT_SHA and o['library']==digest
            and o['scope']==sha256_file(b/'cohortJointA/scope.json') and o['device']=='NVIDIA GeForce RTX 4090',
            'different dense replay inputs')
    gold=scored(a.oracle/'logits.npy',o['logits'],(2,19,32000))
    require(gold[:,15:].argmax(-1).tolist()==o['tokens'] and o['tokens'][0]!=o['tokens'][1],
            'not two distinct verified continuations')
    arms={};seen=set();last=0
    for name,w in [('cohortSingleA',1),('cohortJointA',2),('cohortJointB',2),('cohortSingleB',1)]:
        d=b/name;s=read(d/'scope.json');u=read(d/'cohort.json')
        require((s['arm'],s['rc'],s['host_gib'],s['limit'],s['swap'],s['gpu_mib'],s['cache_mib'],
                 s['sources'],s['ram_layout'],s['cohort_width'],s['ids'])==
                ('harp',0,4,4<<30,0,2560,[256,1280],'stage','compact',w,ids) and
                s['file_pages']==pages and s['cold_resident_pages']==s['events']['oom']==s['events']['oom_kill']==0 and
                0<s['peak']<=s['limit'] and s['launch']>last and s['cgroup'].endswith('.service') and
                s['cgroup'] not in seen,'invalid envelope or run order')
        seen.add(s['cgroup']);bound(d/'stderr',s['stderr'])
        clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
        require(len(clients)==1,'expected one capped client')
        events=[list(map(int,l.split())) for l in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        require(u['events']==events and [e[1] for e in events]==[t for pair in zip(*o['tokens']) for t in pair]
                and u['outputs']==o['tokens'] and u['ids']==ids and u['library']==digest and u['device']==o['device']
                and u['receipt']==RECEIPT_SHA and u['width']==w and u['probe']==[0,2,0] and
                s['launch']==u['launch']<u['ready']<events[0][-1],'different trajectory, library or control')
        timing=round_timings(events,s['launch']);last=events[-1][-1]
        groups=[[0],[1]] if w==1 else [[0,1]]
        cols=8//w
        expected=[('prompt',g,pos,cols) for g in groups for pos in range(cols,17,cols)]
        expected.extend(('decode',g,pos,1) for pos in (17,18,19) for g in groups)
        byte_totals=[0,0]; io=u['io']; prev_opens=0
        for i,(step,shape) in enumerate(zip(u['steps'],expected,strict=True)):
            phase,g,pos,n=shape;counts=step['counts']
            require((step['phase'],step['members'],step['position'],step['columns'])==shape and
                    step['kv_bytes']==262144*pos*len(g) and step['occupied']==[256<<20,used] and
                    step['opens']-prev_opens==opens[int(i>0)] and counts==(warm if i else cold),
                    'wrong packet plan, active KV or source traffic')
            if phase=='decode':
                require(step['io']-io==warm['ssd_physical'],'direct bytes diverged from OS block reads')
                byte_totals[0]+=step['io']-io;byte_totals[1]+=counts['weight_h2d']
            io=step['io'];prev_opens=step['opens']
        y=scored(d/'logits.npy',u['logits'],gold.shape)
        arms[name]=dict(**timing,max_abs_by_request=lane_errors(y,gold),logits=u['logits'],scope=sha256_file(d/'scope.json'),
                        warm_ssd=byte_totals[0],warm_h2d=byte_totals[1],torch_peak=u['torch_peak'],host_peak=s['peak'])
    gains=[]
    for pair in ('A','B'):
        solo,joint=(arms['cohort'+m+pair] for m in ('Single','Joint'))
        require(all(solo[k]==2*joint[k] for k in ('warm_ssd','warm_h2d')),'expected half the physical traffic')
        gains.append(solo['warm_ns']/joint['warm_ns'])
    return dict(arms=arms,throughput_ratios=gains,passed=min(gains)>=1.5,tokens=o['tokens'],
                library=digest,dense_logits=o['logits'],oracle=sha256_file(a.oracle/'report.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','library','oracle','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();res=audit(a)
    with a.output.open('x') as f:json.dump(res,f,sort_keys=True,allow_nan=False)
    print(res['throughput_ratios'],res['passed'])
    raise SystemExit(0 if res['passed'] else 1)
