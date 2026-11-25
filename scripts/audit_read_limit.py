"""Replay real per-forward budget decisions from the manifest and independent mixed-history logits."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from audit_compact_budget import read,bound,require,scored
from audit_memory_envelope import packet_plan,IDS_SHA,RECEIPT_SHA
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals


def audit(a):
    b=a.root;full=b/'fixtures/full';limit=4<<30;digest=sha256_file(a.library)
    ids=np.load(bound(a.ids,IDS_SHA),allow_pickle=False)[1,:16].tolist()
    r=read(bound(full/'receipt.json',RECEIPT_SHA));cat=read(bound(full/'weights/manifest.json',r['manifest_sha256']))
    pages=sum((p.stat().st_size+4095)//4096 for p in full.rglob('*') if p.is_file())
    oracle=read(a.oracle/'report.json')
    require((oracle['ids'],oracle['receipt'],oracle['library'],oracle['device'])==
            (ids,RECEIPT_SHA,digest,'NVIDIA GeForce RTX 4090'),'wrong independent oracle')
    arms={};seen=set();last=0
    for arm,host,ram,expected in [('readcap4',4,1280,[2,3,3,3,3]),('readcap2',2,256,[2]*5)]:
        d=b/arm;u=read(d/'native.json');s=read(d/'scope.json');o=oracle['arms'][arm]
        require((s['arm'],s['rc'],s['ids'],s['swap'],s['limit'],s['host_gib'],s['gpu_mib'],s['cache_mib'],
                s['aligned_read_budget_bytes'],s['sources'],s['ram_layout'])==
                ('harp',0,ids,0,host<<30,host,2560,[256,ram],limit,'stage','compact') and
                s['file_pages']==pages and s['cold_resident_pages']==s['events']['oom']==s['events']['oom_kill']==0 and
                0<s['peak']<=s['limit'] and s['launch']>last and s['cgroup'].endswith('.service') and
                s['cgroup'] not in seen and sha256_file(d/'scope.json')==o['scope'],'unverified limits or ordering')
        seen.add(s['cgroup']);bound(d/'stderr',s['stderr'])
        require(len(set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text())))==1,
                'one MPS client required')
        events=[list(map(int,row.split())) for row in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        times=measured_intervals(events,u['io'],u['probe'],s['launch']);last=events[-1][-1]
        require(u['events']==events and u['ids']==ids and u['receipt']==RECEIPT_SHA and u['library']==digest and
                times['tokens']==o['tokens'] and 2 not in o['tokens'][:-1] and u['kv_bytes']==19*262144 and
                len(u['steps'])==len(u['read_steps'])==len(u['block_reads'])==5,'wrong run or trajectory')
        plans={(warm,p):packet_plan(cat,256,ram,warm,True,stages=p) for warm in (False,True) for p in range(1,5)}
        for i,(counts,step,actual) in enumerate(zip(u['steps'],u['read_steps'],u['block_reads'],strict=True)):
            warm=i>0
            quotes=[plans[warm,p][0]['ssd_physical'] for p in range(1,5)]
            pick=max(p for p in (2,3) if quotes[p-1]<=limit)
            require(step==dict(phase='prompt' if i<2 else 'decode',members=[0],columns=8 if i<2 else 1,
                    quotes=quotes,prefix=pick,charged=actual,completed=actual,fallback_projections=0) and
                    pick==expected[i] and counts==plans[warm,pick][0] and actual==quotes[pick-1]<=limit,
                    'requested prefix, guarded bytes, OS bytes or independent matrix cost changed')
        require(u['occupied']==[256<<20,plans[True,2][1]] and times['decode_read_bytes']==u['block_reads'][2:],
                'wrong occupancy or external decode accounting')
        y=scored(d/'logits.npy',u['logits'],(19,32000));gold=scored(a.oracle/(arm+'.npy'),o['logits'],y.shape)
        require(np.allclose(y,gold,atol=.002,rtol=.002) and np.array_equal(y.argmax(-1),gold.argmax(-1)) and
                y[15:].argmax(-1).tolist()==o['tokens'] and
                o['spans']==([[0,8,2],[8,19,3]] if host==4 else [[0,19,2]]),'independent history mismatch')
        arms[arm]=dict(**times,steps=u['read_steps'],spans=o['spans'],max_abs=float(np.abs(y-gold).max()),
                       logits=u['logits'],dense=o['logits'],host_peak=s['peak'],scope=o['scope'])
    return dict(arms=arms,library=digest,oracle=sha256_file(a.oracle/'report.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','library','oracle','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();res=audit(a)
    with a.output.open('x') as f:json.dump(res,f,sort_keys=True,allow_nan=False)
    for name,v in res['arms'].items():print(name,[s['prefix'] for s in v['steps']],v['max_abs'])
