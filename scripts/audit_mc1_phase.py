"""Rebuild the phase-16 development decision from actual hybrid losses and ordered ranks."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import numpy as np
from audit_mc1_selector_development import OLD,SCORES,audit as previous_dev
from audit_micro_teacher import ledger,read,require
from audit_micro_wire import GPU,MAP,MANIFEST,verify_admission
from harpq.down_generation import PACK
from harpq.fixed_band_evidence import ranks_from_votes
from harpq.lazy_experts import bound_bytes
from harpq.mc1_phase_policy import ARMS,compare,require_prompt
from harpq.physical_cohort import prompt_pins

WORKER='8da481505a5b8abf173a7346f0abb5b803d72490709132e3f921989c74707619'


def fixed_prefix(lang):
    with np.load(BytesIO(bound_bytes(lang/'fit/maps.npz',MAP,2<<20)),allow_pickle=False) as z:
        return {str(i):sha256((ranks_from_votes(s)[::8]//8).astype('<u2').tobytes()*1024).hexdigest()
                for i,s in enumerate(z['s'])}


def verify_arm(r,arm,panel,ref,seen,cal,old_batch=None,old_windows=None):
    verify_admission(GPU,r['idle'])
    require((r['phase_policy'],r['panel'],r['map'],r['original'],r['pack'],r['gpu'],r['role'],r['mode'])==
            (arm,panel,MAP,MANIFEST,PACK,GPU,'down','cells'))
    require(r['boot']==ref['boot'] and r['scope'].startswith('run-') and r['scope'] not in seen and
            0<r['peak']<=4<<30 and r['down_depths']=={arm:ref['down_depths']} and len(r['batches'])==1)
    events=dict(v.split() for v in r['events'].splitlines());require(events['oom']==events['oom_kill']=='0')
    seen.add(r['scope']);b=r['batches'][0];h=r['phase_hashes']
    require(b['arm']==arm and b['calls']==224 and b['dense_file_bytes']==ref['aligned_bytes_per_forward'] and
            set(h)==set(b['selections'])==set(cal)==set(map(str,range(32))))
    for i,v in b['selections'].items():
        require(v['pages']==4096*472 and 4096<=v['ranges']<=4096*59 and len(h[i])==2 and
                all(re.fullmatch('[0-9a-f]{64}',u) for u in (v['hash'],*h[i])))
        if arm in ('staticmicro','phase16'):require(h[i][0]==cal[i])
    t=np.asarray(r['target_losses'],dtype='f8')
    require(t.shape==(64,64) and np.isfinite(t).all() and t.min()>=0 and r['windows']=={arm:t.mean(1).tolist()})
    if old_batch is not None:require(b==old_batch and old_windows==r['windows'][arm])
    return t


def development(ph,d,lang,pin):
    prev=previous_dev(d);ref=read(d/'verified.json',OLD)
    old=read(d/'cells/result.json',ledger(d/'scores.sha256',SCORES)['cells/result.json'])
    panel=prompt_pins('dev')[0];pins=ledger(ph/'receipts.sha256',pin)
    require(set(pins)=={'worker.tgz'}|{k+'/result.json' for k in ARMS} and pins['worker.tgz']==WORKER)
    bound_bytes(ph/'worker.tgz',WORKER,1<<20)
    seen={old['scope']};cal=fixed_prefix(lang);scores={};hashes={}
    for arm in ARMS:
        path=arm+'/result.json';r=read(ph/path,pins[path])
        require('external' not in r and 'chunk' not in r)
        b=next((b for b in old['batches'] if b['arm']==arm),None)
        scores[arm]=verify_arm(r,arm,panel,ref,seen,cal,b,old['windows'].get(arm))
        hashes[arm]=r['phase_hashes']
    require_prompt(scores['phase16'],scores['staticmicro'])
    changed=[int(i) for i in cal if hashes['phase16'][i][1]!=hashes['micro'][i][1]]
    return dict(worker=WORKER,ledger=pin,prior=prev['record'],pack=PACK,map=MAP,panel=panel,targets=4096,
                prompt_targets=1024,adaptive_targets=3072,scopes=3,changed_continuation_layer_hashes=changed,
                timing=False,external=False,**compare(scores['phase16'],scores['micro'],scores['staticmicro']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('study','down','lang'):p.add_argument(k,type=Path)
    p.add_argument('pin');a=p.parse_args()
    print(json.dumps(development(a.study,a.down,a.lang,a.pin),sort_keys=True,allow_nan=False))
