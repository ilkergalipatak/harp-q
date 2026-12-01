"""Price the preregistered W4 rule; all outputs are fixed-route counterfactuals."""
import argparse
from pathlib import Path
import numpy as np
from audit_marian_bands import require,read
from granite_compact_overlap import basis,encoded,SERIAL
from harpq.granite_disk_w4 import charge,decision
from harpq.granite_native_cache import slot_map

PRICES='79a98ed0346b7fc0ebb6fcea50d1b4aa7d478f7cc376ac898155352f0449b4e3'


def screen(ctx,serial,prices,portable):
    reference=read(prices,PRICES);panels,_=basis(ctx,serial,portable);arms={}
    for panel,(_,_,inputs,_) in panels.items():
        _,rank,_,routes=inputs
        for width,b in enumerate(('tight','wide'),1):
            key=panel+'/'+b;slots=np.frombuffer(slot_map(rank,True,width=width),'u1').reshape(24,32)
            r=charge(routes,slots)
            old,new=[r[k][2:,16:].sum((0,1)).tolist() for k in ('control','candidate')]
            n=int(r['w4_pairs'][2:,16:].sum())
            require(old==reference['workers'][key]['decode'] and
                    r['control'].sum((0,1)).tolist()==reference['workers'][key]['all'] and
                    np.array_equal(r['control'][...,0],r['candidate'][...,0]) and
                    np.all(r['control'][...,1:]-r['candidate'][...,1:]==r['w4_pairs'][...,None]*393216),
                    'independent geometry or rate comparison changed')
            arms[key]=dict(control=old,w4=new,eligible=n,file_reduction=1-new[1]/old[1],
                           passes=decision(old[1],new[1],old[0],new[0]))
    return dict(prices=PRICES,serial=SERIAL,workers=arms,decode_steps=384,live_routes=False,
                actual_w4_io=False,passes=all(v['passes'] for v in arms.values()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ctx','serial','prices'):p.add_argument(k,type=Path)
    p.add_argument('--portable',action='store_true');a=p.parse_args()
    print(encoded(screen(a.ctx,a.serial,a.prices,a.portable)).decode(),end='')
