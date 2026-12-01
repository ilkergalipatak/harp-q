"""Reassemble disjoint halves; rederive the paired bounds independently by multiplicity."""
import argparse,json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from harpq import qlang
from harpq.down_generation import PACK,DOWNS
from harpq.fallback_transfer import transfer
from harpq.lazy_experts import bound_bytes
from harpq.mlp_leaf_trade import DEV_SEAL,request
from harpq.physical_cohort import PROMPT_DEV
from harpq.qswap import MAP
from audit_fallback_history import GPU,MANIFEST,verify_admission,read
from audit_gate_table_dev import Q4
from qualify_down_fallback import TABLE

FIT='be5fd5d06b2e2c5b6c76d86f61fc1b4d0010863015b38a21fe9b0ebc7a8cba20'

def audit(root,panel,q4,fit,pins):
    ids=np.load(BytesIO(bound_bytes(panel,PROMPT_DEV,65536)),allow_pickle=False)
    previous=read(fit,FIT)['changes'];baseline=read(q4,Q4)
    if set(previous)!=DOWNS or baseline['panel']!=PROMPT_DEV or ids.shape!=(64,65):raise ValueError('input identity')
    scopes=set();boots=set();loss={};j=0
    for arm in ('ordinary','learned'):
        halves=[]
        for half in (0,1):
            v=read(root/f'{arm}-{half}'/'result.json',pins[j]);j+=1
            verify_admission(GPU,v['idle']);scopes.add(v['scope']);boots.add(v['boot'])
            if ((v['mode'],v['half'],v['table'],v['changes'])!=(arm,half,TABLE if arm=='learned' else None,
                    previous if arm=='learned' else {}) or
                (v['panel'],v['fit'],v['dev'],v['arm'],v['original'],v['mc1'],v['map'],v['gpu'])!=(
                    PROMPT_DEV,qlang.SEAL,DEV_SEAL,'center',MANIFEST,PACK,MAP,GPU) or
                v['ids']!=sha256(ids[32*half:32*(half+1)].tobytes()).hexdigest() or
                (v['calls'],v['model_stage_bytes'])!=(224,5880938496) or not 0<v['peak']<=4<<30 or
                any(v['events'][k]!='0' for k in ('oom','oom_kill')) or len(v['routes'])!=64):raise ValueError('invalid forward')
            for i in range(32):
                up,dn=[v['routes'][f'{i}-{k}'] for k in ('up','down')]
                request('center',up['last'],dn['last'])
                if any(r['shape']!=[32,64,n] or len(bytes.fromhex(r['sha']))!=32 for r,n in ((up,59),(dn,112))):
                    raise ValueError('incomplete selections')
            a=np.asarray(v['target_losses'],'f8')
            if a.shape!=(32,64):raise ValueError('short half')
            halves.append(a)
        loss[arm]=np.concatenate(halves)
    if len(scopes)!=4 or len(boots)!=1 or len(pins)!=4:raise ValueError('wrong scopes')
    loss['q4']=np.asarray(baseline['rows']);g=transfer(loss['learned'],loss['ordinary'],loss['q4'])
    draws=np.random.default_rng(620476).integers(0,64,(10000,64))
    counts=np.stack([np.bincount(d,minlength=64) for d in draws])
    for key,row in g['rows'].items():
        left,right=key.split('_vs_');d=(loss[left][:,16:]-loss[right][:,16:]).mean(1)
        upper=100*np.expm1(np.quantile(counts@d/64,.95))
        if abs(upper-row['upper'])>1e-10:raise ValueError('independent resampling mismatch')
    return dict(**g,pins=pins,window_targets=[64,64],suffix_targets=3072,
                suffix_ppl={k:float(np.exp(v[:,16:].mean())) for k,v in loss.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','panel','q4','fit'):p.add_argument(k,type=Path)
    p.add_argument('pins',nargs=4);a=p.parse_args()
    print(json.dumps(audit(a.root,a.panel,a.q4,a.fit,a.pins),sort_keys=True,allow_nan=False))
