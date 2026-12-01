"""Replay the registered W6 effects and turnover counts without weights, tapes or a GPU."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np


def replay(v):
    if v['scopes']!=7 or len(v['windows'])!=7:raise ValueError('incomplete intervention')
    ix=np.random.Generator(np.random.PCG64(620473)).integers(0,64,(10000,64))
    # Resampling multiplicities and sorted-rank interpolation, independent of
    # the producing code's indexed resamples and np.quantile calls.
    counts=np.stack([np.bincount(row,minlength=64) for row in ix]).astype('f8')
    out={}
    for arm in ('original','anchor'):
        phases={}
        for phase,n in [('suffix',48),('prefill',16)]:
            cells=(f'{arm}-{arm}',f'table-{arm}',f'{arm}-table','table-table')
            a,b,c,d=[np.array(v['windows'][key][phase]) for key in cells]
            if any(w.shape!=(64,) or not np.isfinite(w).all() or w.min()<0 for w in [a,b,c,d]):
                raise ValueError('bad window evidence')
            weights=((b-a)+(d-c))/2;routes=((c-a)+(d-b))/2
            arrays=dict(weight_old_route=b-a,route_old_weight=c-a,weight_new_route=d-c,
                route_new_weight=d-b,interaction=(d-b)-(c-a),weight_average=weights,
                route_average=routes,total=d-a,weight_minus_route=weights-routes)
            result=v['effects'][arm][phase]
            if result.keys()!=arrays.keys():raise ValueError('wrong effect inventory')
            for k,x in arrays.items():
                draws=np.sort(counts@x/64)
                def percentile(p):
                    at=p*(len(draws)-1);i=int(at)
                    return draws[i]+(at-i)*(draws[i+1]-draws[i])
                check=[math.fsum(x)/64,percentile(.025),percentile(.975)]
                if not np.allclose(check,[result[k]['mean'],*result[k]['ci95']],rtol=0,atol=1e-12):
                    raise ValueError('paired uncertainty changed: '+k)
            total=v['routes'][arm]['totals'][phase]
            layers=v['routes'][arm]['layers']
            if len(layers)!=32:raise ValueError('incomplete model')
            for layer in layers:
                z=layer[phase];h=z['hist']
                if (len(h)!=60 or any(type(k)!=int or k<0 for k in h) or z['sites']!=64*n or
                    sum(h)!=z['sites'] or sum(h[1:])!=z['set_changed'] or h[0]!=z['unchanged']+z['order_only']
                    or sum(i*c for i,c in enumerate(h))!=z['replaced']):raise ValueError('invalid turnover')
            if any(total[k]!=sum(row[phase][k] for row in layers) for k in total):raise ValueError('wrong route totals')
            phases[phase]=dict(milli_nats={k:[1000*c for c in (result[k]['mean'],*result[k]['ci95'])]
                for k in ('weight_average','route_average','interaction','weight_minus_route','total')},routes=total)
        out[arm]=phases
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('file',type=Path);p.add_argument('pin')
    args=p.parse_args();raw=args.file.read_bytes()
    if sha256(raw).hexdigest()!=args.pin:raise ValueError('report pin mismatch')
    print(json.dumps(replay(json.loads(raw)),sort_keys=True))
