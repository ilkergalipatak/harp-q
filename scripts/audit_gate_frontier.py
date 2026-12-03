"""Compute the pre-registered byte gate, not the quality of a guessed selector."""
import hashlib
import json
import os
from pathlib import Path
from gate_frontier import best_flat,minimum_omissions
from gate_transport import MID,ROLE,groups


def run(root):
    verified=(root/'census-verified.json').read_bytes()
    assert hashlib.sha256(verified).hexdigest()==os.environ['CENSUS_PIN']
    brief=json.loads(verified);blob=(root/'census.json').read_bytes()
    assert hashlib.sha256(blob).hexdigest()==brief['receipt'];c=json.loads(blob)
    rows=c['records'];base,flat=brief['price']['total'];cp,cs=brief['price']['index']
    assert [(r['k'],r['hit']) for r in rows]==list(groups()) and len(rows)==448 and all(r['w']==1 for r in rows)
    other=6851395584
    candidates=[];pays=[];fixed=[];loans=[]
    for r in rows:
        i=r['k'];p,m,t,s=r['lengths'];even=i//14%2==0
        cost=16*(2048*144 if even else ROLE+MID)
        assert bool(t)==even and s>0
        candidates.append((i,cost,s));pays.append(9*(p+m)+6*t);fixed.append(s*(6 if r['hit'] else 9))
        if even:loans.extend([t]*5)
    assert other+9*cp+sum(pays)==base and other+9*cs+sum(fixed)==flat and len(loans)==1120
    cap=210<<20;used,value,chosen=best_flat(candidates,cap)
    optimized=other+9*cs+9*sum(r[2] for r in candidates)-3*value
    assert used<=cap and optimized<=flat and sum(v[1] for v in candidates if rows[v[0]]['hit'])==cap
    floor=base-sum(loans)
    def score(static):
        minimum,missing=minimum_omissions(base,static,loans)
        return dict(static=static,full_saving=1-base/static,all_low_window_saving=1-floor/static,
                    minimum_omissions=minimum,missing_bytes=missing,threshold=95*static//100)
    return dict(full=base,low_window_floor=floor,available_omissions=len(loans),
                fixed=score(flat),optimized=score(optimized),static_cache_bytes=used,
                static_high_groups=chosen,static_one_warm_hit_bytes=value)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(run(Path.cwd()),sort_keys=True,allow_nan=False))
