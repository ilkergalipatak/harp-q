"""Direct storage-only replay of the quality-qualified wide8 working set."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_rank_budget import MANIFEST,read
from audit_w2_first import BANK
from budget_scope import cgroup
from harpq.anchor_residency import sizes
from harpq.b1_reader import cost,placement
from harpq.integrity import sha256_file
from harpq.qsmall import admission_limits
from harpq.ram_parents import sweep_measurements
from harpq.w4_activation import CATALOG,wide8_stages
from read_mistral_parent_sweep import measure


def files(a,gib):
    ix=read(a.index,MANIFEST)['matrices'];b=read(a.bank,BANK)['matrices'];v=read(a.fit,CATALOG)['matrices']
    costs={n:cost(b[n],'t',4 if n.endswith('.down_proj') else 2) if n in b else sizes(m,4) for n,m in ix.items()}
    gp,hp,_=admission_limits(gib);slots=placement(costs,gp-(8<<20)-49152,hp-(8<<20))
    roots={'bank':a.bank.parent,'attention':a.index.parent,'diag':a.fit.parent/'diag'}
    specs=[(n,k,z,roots[t]/(n+'.'+k),h) for n in sorted(set(ix)-set(slots)) for t,k,z,h in wide8_stages(n,ix,b,v)]
    if sum(z[2] for z in specs)!={2:4090494976,4:2306867200}[gib]:raise ValueError('wrong wide8 working set')
    return specs


def audit(a):
    groups={2:[],4:[]};seen=set();runs={}
    for label,gib in [('a',4),('b',2),('c',2),('d',4)]:
        p=a.out/('storage-'+label)/'receipt.json';h=sha256_file(p);r=read(p,h,1<<20)
        spec=files(a,gib);want=[[n,k,z,pin] for n,k,z,_,pin in spec]
        ms=sweep_measurements(r,want,gib,8)
        if r['scope'] in seen:raise ValueError('duplicate direct I/O process')
        seen.add(r['scope']);groups[gib].extend(ms)
        runs[label]=dict(sha=h,gib=gib,files=len(spec),bytes=r['sweeps'][0]['bytes'],calls=r['sweeps'][0]['calls'],
                         max_guest_extra=max(z['guest']-z['bytes'] for z in r['sweeps']),ms=ms)
    return dict(runs=runs,clocks={str(k):dict(mean_ms=float(np.mean(v)),p95_ms=float(np.percentile(v,95)),min_ms=min(v)) for k,v in groups.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('index','bank','fit','out'):p.add_argument(n,type=Path)
    p.add_argument('--gib',type=int,choices=(2,4));a=p.parse_args()
    if a.gib:
        a.lanes=8;measure(a,cgroup(a.gib),files(a,a.gib))
    else:print(json.dumps(audit(a),sort_keys=True,allow_nan=False))
