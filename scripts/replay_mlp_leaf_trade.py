"""Reconcile six real file/H2D rows with the scored requests and independently pair losses."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from audit_mlp_leaf_trade import GPU, inspect, verify_admission
from harpq.lazy_experts import bound_bytes
from harpq.mlp_leaf_trade import ARMS, choice_ceiling, check_transfer, request


def replay(root,pins,physical,pin):
    v=inspect(root,pins);p=json.loads(bound_bytes(physical,pin,32768))
    verify_admission(GPU,p['idle'])
    raw={a:json.loads(bound_bytes(root/a/'result.json',key,1<<20)) for a,key in v['scores'].items()}
    if (p['scores']!=v['scores'] or p['gpu']!=GPU or not 0<p['peak']<=4<<30 or
        p['scope'] in {r['scope'] for r in raw.values()} or len(p['cases'])!=6):
        raise ValueError('wrong physical scope or experiment')
    for (i,arm),r in zip(((i,a) for i in (0,1) for a in ARMS),p['cases'],strict=True):
        if (r['layer'],r['arm'],r['catalog_bytes'])!=(i,arm,132692):raise ValueError('missing catalog or cell')
        pages,down=request(arm,*(raw[arm]['routes'][f'{i}-{k}']['last'] for k in ('up','down')))
        check_transfer(r,pages,down)
        # Independent framed/payload lengths of both parents.
        for parent,(rows,cols,depth) in zip(r['parents'],[(14336,4096,2),(4096,14336,2+i)],strict=True):
            sizes=[cols*(34 if j==0 else 32) for j in range(depth)]
            if any(s%4096 for s in sizes):raise ValueError('unexpected parent geometry')
            framed=sum(s+4096 for s in sizes)  # the nonempty frame header needs one extra page
            if (parent['file'],parent['h2d'])!=(rows//128*framed,rows//128*sum(sizes)):
                raise ValueError('wrong parent bill')
        if r['parents']!=p['cases'][3*i]['parents']:raise ValueError('parents changed across placements')
    # Count resampled occurrences per window, not direct matrix indexing into losses.
    cnt=np.stack([np.bincount(row,minlength=32) for row in
                  np.random.Generator(np.random.PCG64(620478)).integers(0,32,(10000,32))])
    losses={a:np.asarray(doc['target_losses']) for a,doc in raw.items()}
    for ph,sl in [('first16',slice(16)),('suffix',slice(16,None))]:
        for a,b in combinations(ARMS,2):
            z=losses[a][:,sl].mean(1)-losses[b][:,sl].mean(1)
            limits=np.quantile(cnt@z/32,[1/120,119/120])
            ref=v[ph][a+'-'+b]
            if not np.allclose(100*np.expm1([z.mean(),*limits]),ref['relative_ppl_pct'],rtol=0,atol=2e-11):
                raise ValueError('independent paired comparison failed')
    return dict(physical_cases=len(p['cases']),file_h2d=v['leaf_file_h2d'],decision=v['advance'],
                exploratory_choice_ceiling=choice_ceiling(losses))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('physical',type=Path);p.add_argument('pin');p.add_argument('pins',nargs=3)
    a=p.parse_args();print(json.dumps(replay(a.root,a.pins,a.physical,a.pin),sort_keys=True))
