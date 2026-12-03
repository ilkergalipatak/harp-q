"""Non-deployable, fixed-input comparison at two fixed read budgets."""
import json
import os
from pathlib import Path

import numpy as np

from audit_live_prefix import digest, floats, read, rows
from prefix_bound import best_prefixes
from prefix_projection import PREP


def run(pkg,control):
    assert digest(pkg/'prepare.json')==PREP
    prep=read(pkg/'prepare.json')
    gold=[floats(pkg/f'oracle.{p}.f32',(24,4096),h).astype(np.float64)
          for p,h in enumerate(prep['oracle'])]
    assert prep['reference']==digest(control/'projection.jsonl')
    ref=rows(control/'projection.jsonl')
    old=np.concatenate([floats(control/f'{j}.y.f32',(-1,4096),r['output']) for j,r in enumerate(ref)])
    groups=[slice(0,8),slice(8,16),*(slice(j,j+1) for j in range(16,24))]
    losses=[[float(np.square(w[g]-gold[0][g]).sum()) for w in gold[1:]] for g in groups]
    denom=float(np.square(gold[0]).sum())
    assert len(losses)==10 and denom>0
    out=[]
    for p in (2,3):
        cap=len(groups)*p
        sse,cost,chosen=best_prefixes(losses,cap)
        static=sum(r[p-1] for r in losses)
        assert sse<=static and np.isclose(sse,sum(r[k-1] for k,r in zip(chosen,losses,strict=True)))
        out.append(dict(static_bits=2*p,cap=cap*15728640,billed=cost*15728640,bits=[2*k for k in chosen],
                        static_rel_l2=(static/denom)**.5,oracle_rel_l2=(sse/denom)**.5))
    return dict(prepare=PREP,budgets=out, q4k_rel_l2=float((np.square(old-gold[0]).sum()/denom)**.5))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(run(Path(os.environ['PKG']),Path(os.environ['CONTROL'])),sort_keys=True,allow_nan=False))
