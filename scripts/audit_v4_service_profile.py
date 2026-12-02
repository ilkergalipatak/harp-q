"""Audit optimized-profile clocks against actual archived WSL scores and range completions."""
import argparse
import json
from pathlib import Path
from statistics import mean

from audit_live_funded import GPU,check
from audit_v4_reuse_physical import stats
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from harpq.v4_service_profile import partition,signature

PINS={16:'63d1eecab89b3e701dc19ce2d66c3d23844a6cc3af3bd92c9a061017f02bdf19',
      48:'c5fc0df66f0880de724fa50357c40613c2ed4417892a6f37aa3b9be7990a979c'}
MATCH=('gpu','scores','traces','kernel','pool','hot','ids','bank','frame_bytes','cap','gib','cache','index_bytes')


def audit(d,ref):
    cells={};winners=[];passed=True;seen=set()
    for row,pin in PINS.items():
        p=ref/f'history-r{row}-auth-4-a-4-1/data/result.json'
        check(sha256_file(p)==pin,'unverified historical reference')
        old=json.loads(p.read_text())
        for mode in ('plain','probe'):
            p=d/f'history-r{row}-service-{mode}-4-1/data'
            o=json.loads((p/'result.json').read_text());verify_admission(GPU,o['idle'])
            check(o['gpu']==GPU and all(o[k]==old[k] for k in MATCH) and
                  sha256_file(p/'scores.npy')==old['scores'],'different logits, routes or placement')
            ev=dict(line.split() for line in o['events'].splitlines())
            check(o['scope'].startswith('run-') and o['scope'] not in seen|{old['scope']} and
                  0<o['reserved']<=o['cap']==1728<<20 and 0<o['host_peak']<=4<<30 and
                  ev['oom']==ev['oom_kill']=='0' and len(o['steps'])==64,'scope or coverage')
            seen.add(o['scope']);wall=[];streams=[];guest=[]
            for pos,(s,b) in enumerate(zip(o['steps'],old['steps'],strict=True)):
                check(s['ns']>0 and all(s[k]==b[k] for k in ('parents','gate_calls','valid','frame_auth','parent_dma'))
                      and signature(s['ring'])==signature(b['ring']),'changed packet service')
                check(('profile' in s)==(mode=='probe' and pos>=16),'unexpected profiling')
                if pos<16:continue
                check(s['proc']==b['proc'],'guest traffic changed');guest.append(s['proc'])
                if mode=='probe':
                    n=sum(nr>0 for nr in b['frame_auth'][1])
                    calls=dict(parent_prepare=192,parent_upload=64,parent_fence=128,live_rank=64,
                               gate_boundary=32,host_gate=32,queue_prepare=64,pack=64,
                               auth_pack=64,child_upload=64)
                    if n:calls.update(queue_submit_wait=n,native_hash=n)
                    x,y=partition(s,calls,dict(attention=128,ffn=64,parent_upload=64,child_upload=64))
                    wall.append(x);streams.append(y)
            clocks=[s['ns'] for s in o['steps'][16:]]
            cell=dict(ms_mean_p95=stats(clocks),guest_B=mean(guest),reserved=o['reserved'],host_peak=o['host_peak'])
            if wall:
                wall_ms={k:sum(z.get(k,0) for z in wall)/len(wall)/1e6 for k in sorted(set().union(*wall))}
                cell['wall_ms']=wall_ms
                cell['stream_ms']={k:mean(z[k] for z in streams) for k in sorted(streams[0])}
                k=max(wall_ms,key=wall_ms.get);winners.append(k)
                passed &= wall_ms[k]/cell['ms_mean_p95'][0]>=.20 and k!='other'
            cells[f'{row}-{mode}']=cell
        ratio=cells[f'{row}-probe']['ms_mean_p95'][0]/cells[f'{row}-plain']['ms_mean_p95'][0]
        cells[f'{row}-probe']['ratio_to_plain']=ratio;passed &= abs(ratio-1)<=.10
    return dict(cells=cells,leaders=winners,qualified=bool(passed and len(set(winners))==1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('d','ref','out'):p.add_argument(k,type=Path)
    a=p.parse_args();result=audit(a.d,a.ref)
    with a.out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
