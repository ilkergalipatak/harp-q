"""Verify BF16 substitution, unchanged donor selections, all target losses and extra resource charges."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.gate_headroom import verdict
from harpq.gate_route_cross import RAW, ROSTER
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_scale import GATES
from harpq.mistral_spec import SHARDS
from harpq.mixtral_wsl import verify_admission


def audit(root,parent,admission_pin):
    meta=json.loads(bound_bytes(root/'admission.json',admission_pin,1<<20))
    v=json.loads(bound_bytes(root/'result.json',meta['raw'],1<<20))
    ref=json.loads(bound_bytes(parent/'original/result.json',RAW['original'],1<<20))
    verify_admission(ref['gpu'],v['idle'])
    if (meta['kind']!='bf16-gates-fixed-original' or meta['original_tape']!=ROSTER or
        meta['shards']!={n:list(z) for n,z in SHARDS.items()} or
        set(meta['w6_gates'])!=GATES or any(a!=[46333952,44957696,0] for a in meta['w6_gates'].values()) or
        set(meta['projection_stats'])!=GATES or meta['extra_bf16_tensor_bytes']!=3758096384 or
        v['scope']==ref['scope'] or not v['scope'].startswith('run-') or not 0<v['peak']<=4<<30 or
        any(dict(r.split() for r in v['events'].splitlines())[k]!='0' for k in ('oom','oom_kill')) or
        any(v[k]!=ref[k] for k in ('phase_hashes','batches','gpu','panel','phase_policy','pack',
                                    'map','original','mode','role','down_depths'))):
        raise ValueError('changed fixed-route experiment')
    stats=meta['projection_stats']
    if any(x['source'] not in SHARDS or x['bf16_tensor_bytes']!=117440512 for x in stats.values()):
        raise ValueError('BF16 geometry')
    activation={}
    for phase in ('prefill','suffix'):
        a=np.array([stats[n]['stats'][phase] for n in sorted(GATES)],dtype='f8')
        if a.shape!=(32,2) or not np.isfinite(a).all() or np.min(a)<=0:raise ValueError('matched-input probe')
        e,s=a.sum(0);activation[phase]=float(np.sqrt(e/s))
    target=np.array(v['target_losses'])
    if not np.array_equal(target.mean(1),v['windows']['micro']):raise ValueError('window reconciliation')
    return dict(admission=admission_pin,raw=meta['raw'],reference=RAW['original'],
        extra_bf16_tensor_bytes=meta['extra_bf16_tensor_bytes'],model_stage_file=v['batches'][0]['dense_file_bytes'],
        activation_rel_l2=activation,decision=verdict(target,ref['target_losses']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','parent','out'):p.add_argument(k,type=Path)
    p.add_argument('pin');a=p.parse_args();v=audit(a.root,a.parent,a.pin)
    with a.out.open('x') as f:json.dump(v,f,sort_keys=True,allow_nan=False)
