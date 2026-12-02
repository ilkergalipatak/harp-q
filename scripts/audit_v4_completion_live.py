"""Independent score, cache, transfer, budget, CQE and per-token clock audit."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_live_funded import GPU,check
from audit_v4_service_profile import PINS,MATCH
from audit_v4_reuse_physical import stats
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from harpq.v4_service_profile import signature


def audit(d,ref):
    cells={};pairs={};seen=set()
    for row,pin in PINS.items():
        p=ref/f'history-r{row}-auth-4-a-4-1/data/result.json';check(sha256_file(p)==pin,'old identity')
        old=json.loads(p.read_text())
        for w in 'ab':
            times={}
            for m in ('stock','ready'):
                key=f'{row}-{w}-{m}';p=d/f'history-r{row}-join-{m}-{w}-4-1/data'
                o=json.loads((p/'result.json').read_text());verify_admission(GPU,o['idle'])
                check(all(o[k]==old[k] for k in MATCH) and o['gpu']==GPU and
                      sha256_file(p/'scores.npy')==old['scores'],'changed logits, traces, identity or layout')
                ev=dict(l.split() for l in o['events'].splitlines())
                check(o['scope'].startswith('run-') and o['scope'] not in seen|{old['scope']} and
                      o['reserved']==old['reserved']<=o['cap']==1728<<20 and 0<o['host_peak']<=4<<30 and
                      ev['oom']==ev['oom_kill']=='0' and len(o['steps'])==64,'scope or envelope')
                seen.add(o['scope']);times[m]=[];guest=[];early=finished=total=0
                for i,(s,b) in enumerate(zip(o['steps'],old['steps'],strict=True)):
                    check(s['ns']>0 and all(s[k]==b[k] for k in ('parents','valid','gate_calls','frame_auth','parent_dma'))
                          and signature(s['ring'])==signature(b['ring']) and 'profile' not in s and
                          ('joined' in s)==(m=='ready'),'execution mismatch')
                    if m=='ready':
                        for (n,x,y),(bill,pin_,bad) in zip(s['joined'],s['ring'],strict=True):
                            check(not bad and 0<=y<=x<=n==bill[4],'wrong joined-task accounting')
                            if i>=16:early+=x;finished+=y;total+=n
                    if i>=16:
                        check(s['proc']==b['proc'],'different guest reads')
                        times[m].append(s['ns']);guest.append(s['proc'])
                check(m!='ready' or 0<finished<=early<=total,'no observed early validation')
                cells[key]=dict(ms=stats(times[m]),guest_B=float(np.mean(guest)),reserved=o['reserved'],
                                host_peak=o['host_peak'],ranges=total,early=early,finished=finished)
            x=cells[f'{row}-{w}-stock']['ms'];y=cells[f'{row}-{w}-ready']['ms']
            pairs[f'{row}-{w}']=dict(reduction=(1-np.array(y)/x).tolist(),
                faster_positions=int((np.array(times['ready'])<times['stock']).sum()))
    return dict(cells=cells,pairs=pairs,qualified=all(min(p['reduction'])>=.05 for p in pairs.values()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('d','ref','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    with a.out.open('x') as f:json.dump(audit(a.d,a.ref),f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
