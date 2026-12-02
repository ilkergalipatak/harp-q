"""Reproduce fixed-input projection contrasts without weights, torch, or CUDA."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from harpq.down_geometry import FIELDS,compare
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS

PRIOR='1874d54dcaf2547b9d926e24ac7c64fb907a6a3d11f2b764b2d17ad0aff1fabc'
CARRIERS=('v4-v4','v4-tc')


def audit(p,prior):
    r=json.loads((p/'result.json').read_text());old=read(prior/'result.json',PRIOR);scope(r);scope(old)
    check(old['scope']!=r['scope'] and all(r[k]==old[k] for k in
          ('inputs','vbank','book','alt_bank','alt_book','maps','manifest','fit','reference_bytes','position')) and
          r['geometry']=='matched-down-v1' and r['fields']==list(FIELDS) and r['suffix']==[16,64] and
          r['bf16_shards']=={k:h for k,(_,h) in SHARDS.items()} and set(r['pins'])==set(r['routes'])==set(CARRIERS),
          'different carrier graph, inputs or reference')
    w=load(p/'witness.npz',r['witness'],12<<20);prev=load(prior/'witness.npz',old['witness'],8<<20)
    closest=0.;out={};ww={}
    for arm in CARRIERS:
        check(r['pins'][arm]==old['pins'][arm]==sha256_file(p/(arm+'.npz')) and r['routes'][arm]==old['routes'][arm],
              'instrumented carrier changed its language output or policy')
        panels=[]
        for codec in ('v4','tc'):
            windows=[];weights=[]
            for i in range(32):
                base=f'L{i:02d}_{arm}_';key=base+codec+'_'
                for rank in ('ru','rd'):check(np.array_equal(w[base+rank],prev[base+rank]),'mask changed')
                vals=w[key+'window'];sample=w[key+'sample'];ref=w[key+'fp64'];weight=w[key+'weight']
                check(vals.shape==(64,10) and vals.dtype=='f8' and sample.shape==ref.shape==(3,16)
                      and np.isfinite(sample).all() and np.isfinite(ref).all() and weight.shape==(3,)
                      and np.isfinite(weight).all() and (weight>0).all(),'incomplete or invalid measurement')
                gold=np.stack([ref[0],ref[1]+ref[2],ref.sum(0)])
                rel=np.linalg.norm(sample-gold,axis=1)/np.maximum(np.linalg.norm(gold,axis=1),1e-20)
                check(rel.max()<1e-4,'FP64 coordinate dot check');closest=max(closest,float(rel.max()))
                if i==0 and arm==CARRIERS[1]:
                    check(np.array_equal(vals,w[f'L00_{CARRIERS[0]}_{codec}_window']),'first layer inputs differ')
                windows.append(vals);weights.append(weight)
            if codec in ww:check(np.array_equal(ww[codec],weights),'alternate carrier changed weights')
            ww[codec]=np.stack(weights);panels.append(np.stack(windows))
        out[arm]=compare(*panels)
    return dict(carriers=out,weight_sse_ratios=(ww['tc'].sum(0)/ww['v4'].sum(0)).tolist(),max_sample_rel_l2=closest,
                windows=64,positions_per_layer=3072,layers=32)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args();raw=json.dumps(audit(a.run,a.prior),indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
