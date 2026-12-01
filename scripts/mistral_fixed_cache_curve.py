"""Counterfactual residual-only traffic under identical dynamic and fixed LRU pools."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_micro_teacher import archive,ledger,read,require
from audit_micro_wire import MAP
from harpq.fixed_band_curve import band_curve
from harpq.fixed_band_evidence import ranks_from_votes
from harpq.fixed_band_slot import DYNAMIC,cases
from harpq.lazy_experts import bound_bytes


def report(root,study,lang,fixed_pin):
    fixed=read(study/'result.json',fixed_pin);d=root/'quality-slice-v1'
    r=read(d/'result.json',DYNAMIC);pins=ledger(d/'receipts.sha256',r['ledger'])
    require(fixed['passed'] and fixed['dynamic']==DYNAMIC)
    with np.load(BytesIO(bound_bytes(lang/'fit/maps.npz',MAP,2<<20)),allow_pickle=False) as f:
        static=np.stack([ranks_from_votes(s)[::8]//8 for s in f['s']])
    cap=[59,118,448,32*59,32*118,32*448];unit=32768;out={}
    for _,key,i in cases('reload'):
        tag=f'g4-slice{i:03d}-{key}';p=d/tag
        meta=json.loads(bound_bytes(p/'result.json',pins[tag+'/result.json'],2<<20))
        _,pages=archive(p/'teacher.npz',meta['panels']['teacher']['archive'],64)
        row=out[f'{key}/{i}']={}
        for name,q in [('dynamic',pages[:,:,::8]//8),('fixed',np.broadcast_to(static,(64,32,59)))]:
            for order,head in [('layer',None),('online-order',16)]:
                misses=band_curve(q,cap,448,prompt=head)
                require(misses==sorted(misses,reverse=True))
                row[name+'/'+order]=[n*unit for n in misses]
        over=fixed['adjacent_dynamic_sets'][f'{key}/{i}']
        require(row['dynamic/layer'][0]==(64*32*472-over['shared_pages'])*4096 and
                row['fixed/layer']==[32*59*unit]*len(cap) and row['fixed/online-order'][3]==32*59*unit)
    return dict(fixed=fixed_pin,optional_cap_bytes=[n*unit for n in cap],optional_miss_bytes=out,
                measured=False,closed_loop=False,includes_mandatory=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','study','lang'):p.add_argument(n,type=Path)
    p.add_argument('fixed_pin');a=p.parse_args();print(json.dumps(report(**vars(a)),sort_keys=True))
