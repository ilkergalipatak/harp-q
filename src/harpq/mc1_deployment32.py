"""Locked source strata; no outcome or reference ranks enter prompt selection."""
from hashlib import sha256
import math
import numpy as np
from .physical_cohort import panel

ROWS=tuple(range(7,512,16))
PINS={'wiki':'c9eac06e37e7656feaa0bc3c06d7098c503fbf29211ccaf539af1ac65aec7e63',
      'play':'e663cb2f3621b7342fddde5fa9bf34d5713ff83b40b4b308359e9c52e129e9ac'}


def cases(phase):
    if phase=='sentinel':return [('g2-check-play','play',64)]
    if phase!='panel':raise ValueError('unknown deployment phase')
    return [(f'g2-d{r:03}-{k}',k,r) for r in ROWS for k in PINS]


def tapes(wiki,play):
    a={k:panel(p,k) for k,p in [('wiki',wiki),('play',play)]}
    for k,x in a.items():
        if sha256(x[7::16,:17].astype('<u2').tobytes()).hexdigest()!=PINS[k]:
            raise ValueError('wrong sealed deployment tape')
    return a


def decision(row_deltas):
    x=np.asarray(row_deltas,dtype='f8')
    if x.shape!=(32,) or not np.isfinite(x).all():raise ValueError('32 finite paired rows required')
    blocks=x.reshape(8,4).mean(1)
    draws=np.random.Generator(np.random.PCG64(1607)).integers(8,size=(50000,8))
    upper=float(np.quantile(blocks[draws].mean(1),.95,method='linear'))
    return dict(mean=float(x.mean()),blocks=blocks.tolist(),upper=upper,
                relative_ppl_pct=100*math.expm1(x.mean()),upper_ppl_pct=100*math.expm1(upper),
                lower_loss_rows=int((x<0).sum()),**{'pass':upper<=math.log1p(.01)})


def groups():
    roster=[(key,row) for _,key,row in cases('panel')]
    batches=[roster[i:i+8] for i in range(0,64,8)]
    return [(rev,j,batches[j][::-1] if rev else batches[j])
            for rev in (False,True) for j in (range(7,-1,-1) if rev else range(8))]
