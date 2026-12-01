"""Verify complete matched routes, independent window intervals and both down-error sources."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_micro_wire import GPU,MANIFEST
from harpq.down_fixed_headroom import headroom,split
from harpq.down_generation import PACK,DOWNS
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.mlp_leaf_trade import request
from harpq.qleaf import PINS
from harpq.qswap import MAP

ARMS=('capture','replay','exact','selected','omitted','full_upper')


def tape_files(root,roster):
    for i in range(32):
        for key,k,top in [('up',59,448),('down',112,224)]:
            name=f'{i}-{key}';r=roster['routes'][name]
            bank=np.frombuffer(bound_bytes(root/(name+'.u16'),r['sha'],32*64*k*2),'<u2').reshape(2048,k)
            # Independent address test: each ranked list has exactly k distinct in-range entries.
            if bank.max()>=top:raise ValueError('address outside matrix')
            flags=np.zeros((2048,top),bool)
            flags[np.arange(2048)[:,None],bank]=True
            if not (flags.sum(1)==k).all() or bank[63].tolist()!=r['last']:raise ValueError('bad tape')


def audit(root,roster_pin,pins,files=False):
    source=root/'capture/tapes'
    t=json.loads(bound_bytes(source/'roster.json',roster_pin,1<<20))
    if (t['panel'],t['mc1'],t['map'])!=(PINS['fit'],PACK,MAP):raise ValueError('donor identity')
    if files:tape_files(source,t)
    v={a:json.loads(bound_bytes(root/a/'result.json',p,1<<20)) for a,p in zip(ARMS,pins,strict=True)}
    ids={f'{i}-{k}' for i in range(32) for k in ('up','down')}
    if set(t['routes'])!=ids:raise ValueError('missing routes')
    for i in range(32):
        u,d=[t['routes'][f'{i}-{k}'] for k in ('up','down')]
        request('center',u['last'],d['last'])
        if any(z['shape']!=[32,64,k] or len(bytes.fromhex(z['sha']))!=32 for z,k in [(u,59),(d,112)]):
            raise ValueError('invalid rank binding')
    errors={}
    for a,r in v.items():
        verify_admission(GPU,r['idle'])
        if ((r['mode'],r['arm'],r['panel'],r['gpu'],r['map'],r['mc1'],r['original'])!=
            (a,'center',PINS['fit'],GPU,MAP,PACK,MANIFEST) or r['routes']!=t['routes'] or
            r['roster']!=(None if a=='capture' else roster_pin) or
            (r['calls'],r['model_stage_bytes'])!=(224,5880938496) or
            r['bf_bytes']!=3758096384*(a in ('exact','selected','omitted')) or r['all_upper']!=(a=='full_upper')
            or not 0<r['peak']<=4<<30 or any(r['events'][k]!='0' for k in ('oom','oom_kill'))):
            raise ValueError('missing intervention or wrong model bill')
        if a not in ('capture','replay'):
            if set(r['matched'])!=DOWNS:raise ValueError('missing shadow')
            m=np.array([r['matched'][n] for n in sorted(DOWNS)])
            if m.shape!=(32,2,2) or not np.isfinite(m).all() or m.min()<=0:raise ValueError('invalid shadow')
            n,d=m.sum(0).T;errors[a]=np.sqrt(n/d).tolist()
        elif r['matched']:raise ValueError('unexpected intervention')
    if (v['capture']['target_losses']!=v['replay']['target_losses'] or len({r['scope'] for r in v.values()})!=6
        or len({r['boot'] for r in v.values()})!=1):raise ValueError('unmatched control')
    rows={a:np.asarray(r['target_losses']) for a,r in v.items()};c=rows['capture']
    gains={a:headroom(c,rows[a]) for a in ARMS[2:]}
    terms=split(c,rows['selected'],rows['omitted'],rows['exact'])
    for seed in (620482,620481):
        draws=np.random.default_rng(seed).integers(0,32,(10000,32))
        counts=np.stack([np.bincount(x,minlength=32) for x in draws])
        def means(x):
            w=x.mean(1)
            return np.r_[w.mean(),(counts@w)/32]
        def ci(x):return np.r_[x[0],np.quantile(x[1:],[.025,.975])]
        for ph,s in [('first16',slice(16)),('suffix',slice(16,None))]:
            A={a:means(x[:,s]) for a,x in rows.items()}
            if seed==620482:
                for a,res in gains.items():
                    if not np.allclose(res[ph]['relative_ppl_pct'],100*np.expm1(ci(A[a]-A['capture'])),rtol=0,atol=2e-11):
                        raise ValueError('paired headroom mismatch')
            else:
                e,b,f,d=[A[k] for k in ('capture','selected','omitted','exact')]
                for k,h in dict(selected_mnat=(b-e+d-f)/2,omitted_mnat=(f-e+d-b)/2,
                    selected_minus_omitted_mnat=b-f,interaction_mnat=d-b-f+e,total_mnat=d-e).items():
                    if not np.allclose(terms[ph][k],1000*ci(h),rtol=0,atol=1e-10):
                        raise ValueError('attribution check failed')
    return dict(raw=dict(zip(ARMS,pins,strict=True)),roster=roster_pin,headroom=gains,split=terms,
                matched_rel_l2=errors,suffix_ppl={a:float(np.exp(x[:,16:].mean())) for a,x in rows.items()},
                stage_bytes=5880938496,extra_bf_bytes=3758096384,extra_full_upper_body_per_position=32*112*65536)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('roster');p.add_argument('pins',nargs=6);p.add_argument('--files',action='store_true')
    a=p.parse_args();print(json.dumps(audit(a.root,a.roster,a.pins,a.files),sort_keys=True,allow_nan=False))
