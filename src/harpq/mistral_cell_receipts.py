"""Check all 32 layer plans and their original controls before interpreting scores."""
import re
import math
import numpy as np
from .mistral_cells import verdict


def down_external(candidate,previous,q4):
    x,y,z=(np.asarray(v,dtype='f8') for v in (candidate,previous,q4))
    if any(v.shape!=(512,) or not np.isfinite(v).all() or (v<0).any() for v in (x,y,z)):
        raise ValueError('three ordered 512-window loss vectors required')
    draws=np.random.default_rng(620474).integers(0,32,(10000,32));out={}
    for name,ref in [('original',y),('q4',z)]:
        delta=x-ref;strata=delta.reshape(32,16).mean(1);mean=float(strata.mean())
        upper=float(np.quantile(strata[draws].mean(1),.95))
        out[name]=dict(delta_nll=mean,upper_nll=upper,ppl_pct=100*math.expm1(mean),
                       upper_pct=100*math.expm1(upper),window_wins=int((delta<0).sum()),
                       strata_wins=int((strata<0).sum()))
    return dict(**out,advance=out['original']['upper_nll']<0 and out['q4']['upper_nll']<=math.log1p(.01))


def compare(original,control,candidate):
    arms=('staticmicro','micro');changed=[]
    for record in (control,candidate):
        if tuple(b['arm'] for b in record['batches'])!=arms or set(record['windows'])!=set(arms):
            raise ValueError('missing fixed or dynamic full-model arm')
    for idx,a in enumerate(arms):
        base=next(b for b in original['batches'] if b['arm']==a)
        x=control['batches'][idx];y=candidate['batches'][idx]
        if x!=base or control['windows'][a]!=original['windows'][a]:raise ValueError('historical control differs')
        if (x['calls']!=y['calls'] or y['calls']!=224 or x['dense_file_bytes']!=y['dense_file_bytes']
                or x['dense_file_bytes']!=5396496384 or set(y['selections'])!=set(map(str,range(32)))):
            raise ValueError('mismatched full graph or bytes')
        for i in range(32):
            p=x['selections'][str(i)];q=y['selections'][str(i)]
            if (p['pages']!=q['pages'] or q['pages']!=64*64*472 or not re.fullmatch('[0-9a-f]{64}',q['hash'])
                    or not 4096<=q['ranges']<=64*64*59):raise ValueError('changed page budget or invalid plan')
            if a=='staticmicro' and p!=q:raise ValueError('fixed row selection changed')
            if a=='micro' and p['hash']!=q['hash']:changed.append(i)
    return dict(changed_dynamic_layer_hashes=changed,aligned_bytes_per_forward=x['dense_file_bytes'],
                **verdict(*(r['windows'][a] for a in arms for r in (control,candidate))))
