"""Verify three admitted Mistral workers; recompute intervals via bootstrap multiplicities."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_micro_wire import GPU,MANIFEST
from harpq import qgroup,qpredict
from harpq.down_fixed_headroom import headroom
from harpq.down_generation import PACK
from harpq.down_quad_layout import inspect_bank
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.mlp_leaf_trade import request
from harpq.qswap import MAP

OLD='4ff9385bfdd0b2b668fae655588642378a6ea8b7acfa0a5fd7fa3dae07e02ed1'


def audit(root,pin,pins,old):
    raw=bound_bytes(root/'fit/layout.u32',pin,16384)
    changed,moved=inspect_bank(raw)
    identity=sha256(bytes.fromhex('ffff0000')*(32*112)+bytes(2048)).hexdigest()
    arms=('fit','identity','trained')
    v={k:json.loads(bound_bytes(root/k/'result.json',h,1<<20)) for k,h in zip(arms,pins,strict=True)}
    if not changed or len({r['scope'] for r in v.values()})!=3 or len({r['boot'] for r in v.values()})!=1:
        raise ValueError('unchanged layout or incomplete workers')
    for k,r in v.items():
        verify_admission(GPU,r['idle'])
        if ((r['mode'],r['panel'],r['trains_on'])!=(k,(qgroup if k=='fit' else qpredict).PINS['fit'],qgroup.PINS['fit']) or
            (r['gpu'],r['map'],r['original'],r['mc1'],r['fit_control'],r['table'])!=(GPU,MAP,MANIFEST,PACK,OLD,pin) or
            (r['effective'],r['resident_bytes'])!=(identity if k=='identity' else pin,16384) or
            (r['arm'],r['calls'],r['model_stage_bytes'])!=('center',224,5880938496) or
            not 0<r['peak']<=4<<30 or any(r['events'][s]!='0' for s in ('oom','oom_kill')) or
            set(r['routes'])!={f'{i}-{s}' for i in range(32) for s in ('up','down')}):
            raise ValueError('model, cap, route or address mismatch')
        for i in range(32):
            u,d=[r['routes'][f'{i}-{s}'] for s in ('up','down')]
            request('center',u['last'],d['last'])
            if any(z['shape']!=[32,64,n] or len(bytes.fromhex(z['sha']))!=32 for z,n in [(u,59),(d,112)]):
                raise ValueError('bad rank inventory')
    w=v['fit']['witness']
    if (any(v[k]['witness'] is not None for k in arms[1:]) or (w['rows'],w['bytes'])!=(4096,14680064)
            or len(bytes.fromhex(w['wire_sha']))!=32):raise ValueError('missing physical round-trip')
    prev=json.loads(bound_bytes(old,OLD,1<<20))
    if any(v['fit'][k]!=prev[k] for k in ('routes','target_losses','model_stage_bytes','calls','mc1','map','original')):
        raise ValueError('fit changed its natural control')
    a,b=[np.asarray(v[k]['target_losses']) for k in arms[1:]]
    est=headroom(a,b)
    ix=np.random.default_rng(620482).integers(0,32,(10000,32))
    counts=np.stack([np.bincount(row,minlength=32) for row in ix])
    for phase,s in [('first16',slice(16)),('suffix',slice(16,None))]:
        delta=b[:,s].mean(1)-a[:,s].mean(1)
        ci=100*np.expm1(np.r_[delta.mean(),np.quantile(counts@delta/32,[.025,.975])])
        if not np.allclose(ci,est[phase]['relative_ppl_pct'],rtol=0,atol=2e-11):raise ValueError('interval mismatch')
    return dict(advance=est['suffix']['direction']=='benefit',quality=est,
        suffix_ppl={k:float(np.exp(x[:,16:].mean())) for k,x in zip(arms[1:],(a,b),strict=True)},
        changed_groups=changed,hot_quads_from_original_second_half=moved,total_groups=32*112,
        layout=pin,identity=identity,witness=w,stage_bytes=5880938496,resident_table=16384,
        raw=dict(zip(arms,pins,strict=True)),fit_control=OLD)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('old',type=Path)
    p.add_argument('layout');p.add_argument('pins',nargs=3)
    a=p.parse_args();print(json.dumps(audit(a.root,a.layout,a.pins,a.old),sort_keys=True,allow_nan=False))
