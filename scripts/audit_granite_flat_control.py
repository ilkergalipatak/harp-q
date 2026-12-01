"""Weight-free replay of the three placement-neutral GPU measurements."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_marian_bands import GPU,read,require
from harpq.granite_flat_control import geometry,verify_call
from harpq.granite_progressive import BF16_INDEX,name_for
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from prepare_granite_flat_control import PINS

ROUTES='7a8474955dc48b1b2c3d46bb7333f249de55264372afd8e6b46e6db32c766179'
IMAGES='cccd68da0e0ee15793e4b6a0d1d757ffdde7e13b20b1155a42a0ec3348a84c5d'
HQ='6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f'


def audit(study,original,workers_pin):
    idx=read(study/'images.json',IMAGES);source=read(original,HQ)
    routes=read(study/'routes.json',ROUTES);names=set();sizes=np.zeros(3,dtype='i8')
    require(source['original']==idx['source']==BF16_INDEX and idx['values']==1207959552 and
            idx['version']=='flat-g32-control-v1' and source['codec']=='HQRG3201','wrong source/format')
    for l in range(24):
        for e in range(32):
            for part,c in (('input',1024),('output',512)):
                name=name_for(l,e,part);names.add(name);p=source['matrices'][name];s=idx['images'][name]
                s6,s8=[s[str(b)][0] for b in (6,8)]
                require(p['shape']==[1024,c] and (s6,s8)==tuple(geometry((1024,c),b) for b in (6,8))
                        and sum(p['size'])==projection_bill(part,4)[0],'bank extent mismatch')
                sizes+=[sum(p['size']),s8,s6+s8]
    require(set(source['matrices'])==set(idx['images'])==names,'extra or missing records')
    require([r['source'] for r in routes]==list(PINS) and all(r['request']==2 and r['position']==16 and
            len(r['routes'])==24 and all(len(set(ids))==len(ids)==8 for ids in r['routes']) for r in routes),
            'study selectors changed')
    modes=['progressive','single','dual'];run=study/'run';ledger=run/'workers.sha256'
    require(sha256_file(ledger)==workers_pin,'wrong worker ledger')
    pairs=[line.split() for line in ledger.read_text().splitlines()]
    require([name for _,name in pairs]==[m+'.json' for m in modes],'wrong roster')
    reference=None;end=0;boot=None;scopes=set();cells={}
    for mode,(pin,file),bank in zip(modes,pairs,sizes,strict=True):
        w=read(run/file,pin);verify_admission(GPU,w['idle'])
        require((w['mode'],w['routes'],w['gpu'],w['identity'],w['torch'],w['cuda'])==
                (mode,ROUTES,GPU,HQ if mode=='progressive' else IMAGES,'2.7.1+cu126','12.6')
                and boot in (None,w['boot']) and end<=w['begin']<w['end'] and w['scope'].startswith('run-')
                and w['scope'] not in scopes and w['host_limit']==4<<30 and w['swap']==0
                and 0<w['host_peak']<=w['host_limit'] and w['allocated_peak']>0,'unqualified run')
        boot=w['boot'];end=w['end'];scopes.add(w['scope'])
        if reference is None:reference=[[x[-1] for x in row['calls']] for row in w['rows']]
        cells[mode]=dict(bank=int(bank),positions=[])
        for sel,obs,gold in zip(routes,w['rows'],reference,strict=True):
            plan=[(l,e,rank,p) for l,ids in enumerate(sel['routes']) for rank,e in enumerate(ids)
                  for p in ('input','output')]
            sums=np.sum([verify_call(x,*args,mode,h) for x,args,h in zip(obs['calls'],plan,gold,strict=True)],axis=0)
            require(len(plan)==384 and obs['guest']>=sums[1],'wrong observed direct IO')
            cells[mode]['positions'].append(dict(projections=len(plan),reads=int(sums[0]),
                file=int(sums[1]),h2d=int(sums[2]),guest=obs['guest']))
    return dict(routes=ROUTES,images=IMAGES,workers=workers_pin,cells=cells,
                unique_route_positions=len({tuple(e for ids in r['routes'] for e in ids) for r in routes}),
                images_sidecar=(study/'images.json').stat().st_size,hq_sidecar=original.stat().st_size,
                matched_projection_outputs=sum(map(len,reference)),timing=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path)
    p.add_argument('original_manifest',type=Path);p.add_argument('workers_sha')
    a=p.parse_args();print(json.dumps(audit(a.study,a.original_manifest,a.workers_sha),sort_keys=True,allow_nan=False))
