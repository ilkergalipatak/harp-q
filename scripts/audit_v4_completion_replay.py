"""Portable replay of authenticated per-role clocks against real prior GPU execution."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_live_funded import check
from audit_v4_reuse_physical import stats
from audit_v4_service_profile import PINS
from harpq.conditional_up import VBANK
from harpq.v4_completion_replay import check_role,qualifies
from replay_v4_completions import archived,BUILD,MODES

def audit(d,wd,hot_root=None):
    seen=set();cells={}
    for row in PINS:
        hist,requests=archived(d,row,hot_root)
        for wave in 'ab':
            for mode in MODES:
                key=f'{row}-{wave}-{mode}';o=json.loads((wd/f'{key}.json').read_text())
                events=dict(x.split() for x in o['events'].splitlines())
                check((o['row'],o['mode'],o['build'],o['history'],o['bank'])==
                      (row,mode,BUILD,PINS[row],VBANK) and o['scope'] not in seen and
                      o['scope'].startswith('run-') and 0<o['host_peak']<=4<<30 and
                      events['oom']==events['oom_kill']=='0','scope or inputs')
                seen.add(o['scope']);clocks=[];guests=[];fast=done=role_early=tasks=0
                for at,(pos,guest,roles) in zip(range(15,64),o['positions'],strict=True):
                    check(pos==at and len(roles)==64 and guest==hist['steps'][pos]['proc']-8192,
                          'wrong position or guest bytes')
                    ns_sum=0
                    for j,(ns,bill,w,pin) in enumerate(roles):
                        req=requests[pos][j];check_role(req,bill,req,w,mode)
                        check((ns>0)==bool(req) and pin==hist['steps'][pos]['ring'][j][1]==
                              sha256(np.asarray(req,'<u8').tobytes()).hexdigest(),'different native receipt')
                        ns_sum+=ns
                        if pos>=16:
                            tasks+=w[0];fast+=w[1];done+=w[2];role_early+=bool(w[1])
                    if pos>=16:clocks.append(ns_sum);guests.append(guest)
                cells[key]=dict(ms=stats(clocks),guest_B=float(np.mean(guests)),early=fast,ended_early=done,
                                roles_early=role_early,ranges=tasks,peak=o['host_peak'])
    pairs={f'{r}-{w}':{c:(1-np.array(cells[f'{r}-{w}-ready']['ms'])/cells[f'{r}-{w}-{c}']['ms']).tolist()
                        for c in ('stock','barrier')} for r in PINS for w in 'ab'}
    return dict(cells=cells,pairs=pairs,qualifies_live=qualifies(cells))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('d','wd','out'):p.add_argument(k,type=Path)
    p.add_argument('--hot-root',type=Path)
    a=p.parse_args();v=audit(a.d,a.wd,a.hot_root)
    with a.out.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
