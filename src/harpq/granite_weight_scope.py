"""Fixed factorial design for two weight origins on the same Granite engine."""
from math import isfinite
import numpy as np


def validated_scores(rec, ids):
    if not (ids.shape==(64,73) and rec.shape==(64,64) and np.array_equal(rec['target'],ids[:,9:])
            and np.isfinite(rec['loss']).all() and rec['loss'].min()>=0
            and rec['pred'].min()>=0 and rec['pred'].max()<49152):
        raise ValueError('invalid or shifted past-8 score records')
    return rec['loss']


def experts():
    return {f'blk.{i}.ffn_{k}_exps.weight' for i in range(24) for k in ('gate','up','down')}


def effects(cells):
    if set(cells)!=set('BESQ') or not all(isfinite(v) for v in cells.values()):raise ValueError('four finite means required')
    b,e,s,q=(cells[k] for k in 'BESQ')
    expert=((e-b)+(q-s))/2;shared=((s-b)+(q-e))/2;total=q-b
    dominant=None
    if total and expert*shared>=0:
        if expert/total>=.75:dominant='experts'
        if shared/total>=.75:dominant='shared'
    return dict(expert=expert,shared=shared,interaction=q-e-s+b,total=total,dominant=dominant)


def history_contrast(cold, warm):
    """Within-window changes; retain the pairing of all eight measurements."""
    values=[]
    for arms in (cold,warm):
        if set(arms)!=set('BESQ') or any(a.shape!=(64,64) or not np.isfinite(a).all() for a in arms.values()):
            raise ValueError('invalid factorial panels')
        values.append([effects({k:float(a[j].mean()) for k,a in arms.items()}) for j in range(64)])
    draws=np.random.default_rng(620414).integers(0,16,(5000,16))
    out={}
    for k in ('expert','shared','total'):
        delta=np.array([w[k]-c[k] for c,w in zip(*values,strict=True)]).reshape(16,4).mean(1)
        out[k]=dict(delta=float(delta.mean()),upper95=float(np.quantile(delta[draws].mean(1),.95)))
    return out
