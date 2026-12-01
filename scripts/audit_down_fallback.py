"""Independently verify the even-layer fit, held-out errors, and paired language comparison."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_micro_wire import GPU,MANIFEST
from harpq import qlang
from harpq.down_fallback import gate,geometry,unwire,wire
from harpq.down_fixed_headroom import headroom
from harpq.down_generation import PACK,DOWNS
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import SHARDS
from harpq.mixtral_wsl import verify_admission
from harpq.mlp_leaf_trade import request
from harpq.qswap import MAP


def read(path,pin):return json.loads(bound_bytes(path,pin,1<<20))


def weights(root,manifest,pin,record):
    t=unwire(bound_bytes(root/'fit/fallback.f16',pin,4096));w=read(root/'fit/weights.json',record)
    rows={int(i):r for i,r in w['layers'].items()};passed,ratios=gate(rows)
    if (passed!=w['advance'] or not passed or w['table']!=pin or w['mc1']!=PACK or
        w['shards']!={k:list(v) for k,v in SHARDS.items()} or not 0<w['peak']<=4<<30 or
        any(w['events'][s]!='0' for s in ('oom','oom_kill'))):raise ValueError('weight provenance')
    diff={};meta=read(manifest,PACK)['matrices']
    for d in (2,3):
        ids=[i for i in range(32) if rows[i]['depth']==d]
        base,left,right=geometry(d);tot=np.zeros((3,len(base)));reduction=np.zeros(len(base))
        for i in ids:
            r=rows[i];n=f'model.layers.{i}.mlp.down_proj';m=np.array(r['moments'])
            if (m.shape!=tot.shape or not np.isfinite(m).all() or m.min()<0 or
                r['sources']!=meta[n]['sha'][:d] or r['bytes']!=sum(meta[n]['size'][:d]) or
                r['weight_count']!=4096*14336//16):raise ValueError('invalid weighted layer')
            # Direct, independently accumulated BF16 errors should agree with the expanded quadratic.
            def sse(v):
                x=v.astype('f8')
                return m[2]+x*(m[0]*x-2*m[1])
            old=sse(base)
            np.testing.assert_allclose(old.sum(),r['old'],rtol=1e-9)
            if i%2:
                new=sse(t[d]);np.testing.assert_allclose(new.sum(),r['new'],rtol=1e-9)
                reduction+=old-new
            else:tot+=m
        val=np.clip(tot[1]/tot[0],left,right).astype('<f2')
        if val.tobytes()!=t[d].tobytes() or abs(ratios[d]-w['ratios'][str(d)])>1e-13:raise ValueError('fit mismatch')
        diff[d]=float(reduction[0]/reduction.sum())
    return dict(heldout_sse_ratio=ratios,code_zero_share_of_net_sse_reduction=diff,
                sampled_per_layer=4096*14336//16,all_odd_improved=passed)


def audit(root,manifest,pin,record,pins):
    fit=weights(root,manifest,pin,record)
    ident=sha256(wire({d:geometry(d)[0] for d in (2,3)})).hexdigest()
    arms=('ordinary','identity','learned')
    v={k:read(root/k/'result.json',h) for k,h in zip(arms,pins,strict=True)}
    if len({r['scope'] for r in v.values()})!=3 or len({r['boot'] for r in v.values()})!=1:raise ValueError('scopes')
    for k,r in v.items():
        verify_admission(GPU,r['idle'])
        if ((r['mode'],r['fit'],r['panel'],r['map'],r['gpu'],r['mc1'],r['original'])!=
            (k,qlang.SEAL,qlang.PINS['fit'],MAP,GPU,PACK,MANIFEST) or
            (r['weights'],r['table'],r['effective'])!=(record,pin,{'ordinary':None,'identity':ident,'learned':pin}[k]) or
            (r['arm'],r['calls'],r['model_stage_bytes'],r['table_charge'])!=('center',224,5880938496,4096*(k!='ordinary')) or
            not 0<r['peak']<=4<<30 or any(r['events'][s]!='0' for s in ('oom','oom_kill')) or
            set(r['routes'])!={f'{i}-{s}' for i in range(32) for s in ('up','down')} or
            set(r['changes'])!=(set() if k=='ordinary' else DOWNS) or
            any((x==0)!=(k=='identity') or not 0<=x<=4096*14336 for x in r['changes'].values())):
            raise ValueError('incomplete model or budget')
        for i in range(32):
            u,d=[r['routes'][f'{i}-{s}'] for s in ('up','down')]
            request('center',u['last'],d['last'])
            if any(z['shape']!=[32,64,n] or len(bytes.fromhex(z['sha']))!=32 for z,n in ((u,59),(d,112))):
                raise ValueError('incomplete ranks')
    if any(v['ordinary'][k]!=v['identity'][k] for k in ('target_losses','routes')):raise ValueError('identity changed model')
    a,b=[np.asarray(v[k]['target_losses']) for k in arms[1:]]
    est=headroom(a,b);draws=np.random.default_rng(620482).integers(0,32,(10000,32))
    counts=np.stack([np.bincount(z,minlength=32) for z in draws])
    for phase,s in [('first16',slice(16)),('suffix',slice(16,None))]:
        e=b[:,s].mean(1)-a[:,s].mean(1)
        np.testing.assert_allclose(est[phase]['relative_ppl_pct'],
            100*np.expm1(np.r_[e.mean(),np.quantile(counts@e/32,[.025,.975])]),rtol=0,atol=2e-11)
    return dict(**fit,advance=est['suffix']['direction']=='benefit',quality=est,
        suffix_ppl={k:float(np.exp(x[:,16:].mean())) for k,x in zip(arms[1:],(a,b),strict=True)},
        stage_bytes=5880938496,table_charge=4096,learned=pin,weights=record,raw=dict(zip(arms,pins,strict=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('manifest',type=Path)
    p.add_argument('table');p.add_argument('weights');p.add_argument('pins',nargs=3)
    a=p.parse_args();print(json.dumps(audit(a.root,a.manifest,a.table,a.weights,a.pins),sort_keys=True,allow_nan=False))
