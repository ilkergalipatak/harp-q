"""Validate three isolated W6 runs and export window-level arithmetic, not text or token IDs."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from harpq.down_generation import PACK
from harpq.gate_table_dev import compare
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import FIT
from harpq.mistral_gate_scale import decision, GATES
from harpq.mixtral_wsl import verify_admission
from harpq.physical_cohort import PROMPT_DEV
from harpq.qswap import MAP

Q4='0df3aae90f83ad22868f412d1e7e87a5a89f84ced084453a994882e121768321'
W4='1cdd430673d9b6311b6ec94261af1d8f35f370b4c3610199b5e148caa7203fc6'
GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'


def read(path,pin):
    return json.loads(bound_bytes(path,pin,1<<20))


def audit(root,overlay_pin,control,q4):
    base=read(control,W4)
    q=read(q4,Q4)
    if q['panel']!=PROMPT_DEV:raise ValueError('unmatched development Q4')
    pins={}
    for line in (root/'receipts.sha256').read_text().splitlines():
        pin,name=line.split()
        if name in pins:raise ValueError('duplicate receipt')
        pins[name]=pin
    arms=('original','anchor','table')
    if set(pins)!={f'{arm}/{t}.json' for arm in arms for t in ('result','admission')}:
        raise ValueError('incomplete receipt')
    losses={}
    scopes=set();boots=set()
    for arm in arms:
        r=f'{arm}/result.json'; a=f'{arm}/admission.json'
        v=read(root/r,pins[r]);meta=read(root/a,pins[a]);verify_admission(GPU,v['idle'])
        mode=(v['mode'],v['role'],v['phase_policy'],v['map'],v['pack'],v['panel'],v['gpu'])
        if mode!=('cells','down','micro',MAP,PACK,PROMPT_DEV,GPU):raise ValueError('wrong forward')
        if (v['down_depths']!=base['down_depths'] or v['original']!=base['original'] or len(v['batches'])!=1 or
            not 0<v['peak']<=4<<30 or any(dict(z.split() for z in v['events'].splitlines())[k]!='0' for k in ('oom','oom_kill'))):
            raise ValueError('wrong down plan, memory scope or model')
        extra=4096 if arm=='table' else 0
        want={'original':base['original'],'anchor':FIT,'table':overlay_pin}[arm]
        if ((meta['arm'],meta['raw'],meta['gate_manifest'],meta['table_file'])!=(arm,pins[r],want,extra) or
            meta['gate_stage_file']!=1482686464 or set(meta['gates'])!=GATES or
            any(z!=[46333952,44957696,extra] for z in meta['gates'].values())):
            raise ValueError('wrong W6 reads')
        b=v['batches'][0]
        if ((b['arm'],b['calls'],b['dense_file_bytes'])!=('micro',224,5880938496) or
            set(b['selections'])!=set(map(str,range(32))) or
            any(s['pages']!=4096*472 or not 4096<=s['ranges']<=4096*59 or
                not re.fullmatch('[0-9a-f]{64}',s['hash']) for s in b['selections'].values())):
            raise ValueError('incomplete layer traversal or stage budget')
        t=np.asarray(v['target_losses'],'f8')
        if (t.shape!=(64,64) or not np.isfinite(t).all() or t.min()<0 or
            not np.array_equal(t.mean(1),v['windows']['micro'])):raise ValueError('invalid losses')
        losses[arm]=t;scopes.add(v['scope']);boots.add(v['boot'])
    if len(scopes)!=3 or len(boots)!=1:raise ValueError('did not compare three isolated runs on same boot')
    primary=compare(losses['table'],losses['original'],losses['anchor'])
    secondary=decision(losses['table'],q['rows'])
    losses['q4']=np.asarray(q['rows'])
    return dict(primary=primary,vs_q4={k:secondary[k] for k in ('suffix_nll','suffix_upper95','all_nll','prompt_nll')},
        windows={a:{'prefill':x[:,:16].mean(1).tolist(),'suffix':x[:,16:].mean(1).tolist()} for a,x in losses.items()},
        suffix_ppl={a:float(np.exp(x[:,16:].mean())) for a,x in losses.items()},
        model_stage_file=5880938496,table_file=4096,manifest=overlay_pin,q4=Q4,
        ledger=sha256_file(root/'receipts.sha256'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','control','q4','out'):p.add_argument(k,type=Path)
    p.add_argument('overlay_pin')
    a=p.parse_args()
    v=audit(a.root,a.overlay_pin,a.control,a.q4)
    with a.out.open('x') as f:json.dump(v,f,sort_keys=True,allow_nan=False)
