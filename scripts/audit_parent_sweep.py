"""Replay the eight guest-direct parent-only controls without weights or a GPU."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from audit_qcompact import PKG
from audit_rank_budget import MANIFEST, read
from audit_ram_parent_split import EXTERNAL
from harpq.down_generation import DOWNS, PACK
from harpq.integrity import sha256_file
from harpq.ram_parents import disk_stages, sweep_measurements


def audit(root,ext):
    old=read(ext/'result.json',EXTERNAL)
    index=read(ext/'model-free/manifest.json',MANIFEST)['matrices']
    up=read(root/'model-free/group.json',PKG)['matrices']
    mc=read(root/'model-free/mc1.json',PACK)['matrices']
    groups={};scopes=set();runs={}
    for g in (2,4):
        key=f'r0-{g}H'; ref=read(ext/key/'dev-learned/result.json',old['cells'][key]['receipt'],16<<20)
        stages=disk_stages(ref['steps'][1],index)
        if not all(disk_stages(s,index)==stages for s in ref['steps'][2:]):
            raise ValueError('varying authenticated reference files')
        expected=[]; by_matrix=Counter()
        for n,j,size in stages:
            meta=(mc if n in DOWNS else up if n.endswith('.up_proj') else index)[n]
            expected.append([n,j,size,meta['sha'][j]])
            by_matrix[n.rsplit('.',1)[-1]]+=size
        q_ms={f'r{row}':old['cells'][f'r{row}-{g}Q']['clock']['mean_ms'] for row in (0,32)}
        for lanes in (1,8):
            cell=[]
            for path in sorted((root/'storage').glob('b*.json')):
                pin=sha256_file(path);r=read(path,pin)
                if (r['host_gib'],r['lanes'])!=(g,lanes):continue
                ms=sweep_measurements(r,expected,g,lanes)
                if r['scope'] in scopes:raise ValueError('duplicated scope')
                scopes.add(r['scope']);cell.extend(ms)
                runs[path.stem]=dict(pin=pin,gib=g,lanes=lanes,mean_ms=float(np.mean(ms)),
                    p95_ms=float(np.percentile(ms,95)),host_peak=r['peak'],bytes=r['sweeps'][0]['bytes'],
                    max_guest_extra=max(s['guest']-s['bytes'] for s in r['sweeps']))
            if len(cell)!=10:raise ValueError('need two independent clients, five measured sweeps each')
            groups[f'{g}G-{lanes}']=dict(files=len(stages),bytes=sum(x[2] for x in stages),by_matrix=dict(by_matrix),
                    mean_ms=float(np.mean(cell)),p95_ms=float(np.percentile(cell,95)),fastest_ms=min(cell),
                    slowest_ms=max(cell),reference_means_ms=q_ms)
    if len(runs)!=8 or len(list((root/'storage').glob('b*.json')))!=8:raise ValueError('wrong sweep set')
    return dict(groups=groups,runs=runs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ext'):p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.ext),sort_keys=True,allow_nan=False))
