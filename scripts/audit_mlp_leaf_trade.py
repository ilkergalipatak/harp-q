"""Audit the three pinned complete training forwards without model weights or CUDA."""
import argparse
import json
from pathlib import Path
from harpq.down_generation import PACK
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.mlp_leaf_trade import ARMS, DEV_SEAL, bill, decision, request
from harpq.qgroup import SEAL, PINS
from harpq.qswap import MAP
from audit_micro_wire import GPU, MANIFEST


def inspect(root,pins):
    results={a:json.loads(bound_bytes(root/a/'result.json',p,1<<20)) for a,p in zip(ARMS,pins,strict=True)}
    for a,v in results.items():
        verify_admission(GPU,v['idle'])
        if ((v['arm'],v['gpu'],v['original'],v['map'],v['mc1'],v['panel'],v['fit_seal'],v['dev_seal'])
             !=(a,GPU,MANIFEST,MAP,PACK,PINS['fit'],SEAL,DEV_SEAL)
            or (v['calls'],v['model_stage_bytes'])!=(224,5880938496) or not 0<v['peak']<=4<<30
            or not v['scope'].startswith('run-') or any(v['events'][k]!='0' for k in ('oom','oom_kill'))
            or set(v['routes'])!={f'{i}-{k}' for i in range(32) for k in ('up','down')}):
            raise ValueError('incomplete calibration forward')
        for i in range(32):
            request(a,*(v['routes'][f'{i}-{k}']['last'] for k in ('up','down')))
            for k,q in zip(('up','down'),ARMS[a],strict=True):
                z=v['routes'][f'{i}-{k}']
                if z['shape']!=[32,64,q] or len(bytes.fromhex(z['sha']))!=32:raise ValueError('route shape')
    # Same layer-0 gate values for this real position must induce nested up ranks.
    ranks=[results[a]['routes']['0-up']['last'] for a in ('down','center','up')]
    if (any(y[:len(x)]!=x for x,y in zip(ranks,ranks[1:])) or
        len({v['boot'] for v in results.values()})!=1 or len({v['scope'] for v in results.values()})!=3):
        raise ValueError('unmatched layers or admission')
    return dict(scores=dict(zip(ARMS,pins,strict=True)),model_stage_bytes=5880938496,
                leaf_file_h2d=list(bill(*ARMS['center'])),
                **decision({a:v['target_losses'] for a,v in results.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('pins',nargs=3)
    a=p.parse_args();print(json.dumps(inspect(a.root,a.pins),sort_keys=True,allow_nan=False))
