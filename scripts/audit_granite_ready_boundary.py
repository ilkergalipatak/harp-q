"""Verify two actual lane outputs, native copy/read geometry and route precision."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_native import REC,read,require
from audit_marian_bands import GPU
from harpq.granite_extent import span
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

OLD='3d62df7122d4babd1ab50595de715473263f2936a83961e86e94bd0cf72945d4'


def report(native,study,pin,idle):
    verify_admission(GPU,read(study/'idle.json',idle))
    old=native/'exact2';a=read(old/'period.json',OLD);run=study/'run';r=read(run/'period.json',pin)
    require(r['rc']==r['swap']==0 and 0<r['peak']<=r['host_cap']==384<<20 and
            r['boundary_cert']=='c9ca197ff0466c68a4aaf4d40142b8867a1418017041a9e3b2b89700c9fc76d3' and
            all(sha256_file(run/f)==r[k] for f,k in [('scores.bin','scores'),('native.log','log'),('io.txt','io')])
            and sha256_file(old/'scores.bin')==a['scores'],'unsealed operator')
    require(json.loads((run/'scope.json').read_text())=={k:r[k] for k in ('exe','group','host_cap','swap')},
            'wrong host scope')
    logs=(run/'native.log').read_text().splitlines()
    def values(tag):
        rows=[list(map(int,s.split()[1:])) for s in logs if s.startswith(tag+' ')]
        require(len(rows)==1,'missing native receipt');return rows[0]
    require(values('GXPROBE')==[320<<20,200<<20,2],'GPU admission')
    limit,peak,rt,vmm,managed,denied=values('GXBUDGET')
    require(0<peak<=limit==320<<20 and peak<=rt+vmm and managed==denied==0,'device accounting')
    ref=np.fromfile(old/'scores.bin',REC).reshape(2,7,24)
    actual=np.fromfile(run/'scores.bin',REC).reshape(7,24,2).transpose(2,0,1)
    exact={k:np.array_equal(ref[k],actual[k]) for k in REC.names}
    rows=[];serial=[0,0];mixed=shared=0
    for t in range(7):
        for l in range(24):
            ranks=ref['ids'][:,t,l].tolist();ds=[{e:4 if z<2 else 3 for z,e in enumerate(rank)} for rank in ranks]
            for e in sorted(ds[0].keys()|ds[1].keys()):
                depths=[d.get(e,0) for d in ds]
                def bill(depth):return [sum(span(p,0,depth)[j] for p in ('input','output')) for j in (1,2)]
                for depth in filter(bool,depths):
                    for j,v in enumerate(bill(depth)):serial[j]+=v
                rows.append([t,l,e,*depths,max(depths),*bill(max(depths))])
                shared+=int(all(depths));mixed+=int(all(depths) and depths[0]!=depths[1])
    seen=np.loadtxt(run/'io.txt',dtype='i8')
    require(np.array_equal(seen,rows) and mixed>0,'wrong layer/expert/individual precision or read')
    total=seen[:,-2:].sum(axis=0).tolist()
    calls,reads,file,h2d,guest=values('GNREADY')
    require(calls==reads==len(rows) and [file,h2d]==total and guest>=file,'physical counter mismatch')
    return dict(prior=OLD,period=pin,idle=idle,lanes=336,layer_pairs=168,shared=shared,mixed=mixed,
                exact=exact,pass_boundary=all(exact.values()),union_reads=calls,union_file_h2d=total,
                independent_file_h2d=serial,guest=guest,host_peak=r['peak'],tracked_gpu_peak=peak,latency_claim=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('native',type=Path);p.add_argument('study',type=Path)
    p.add_argument('pin');p.add_argument('idle');a=p.parse_args();print(json.dumps(report(**vars(a)),sort_keys=True))
