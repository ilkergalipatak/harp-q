"""Evaluate only the training-only, frozen model-wide maps."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_marian_bands import read,require
from harpq.granite_global_residency import layout_steps,optimal_file
from harpq.granite_prompt_slots import _tiers,passes
from screen_granite_retained_suffix import serial_rosters
from screen_granite_prompt_slots import PINS

MAP='10e2cc2d59a162b660d26e1a4977b2e92dc2af287b0c0a87850b6acc54f17738'


def audit(mapping,regression,confirmation,hindsight=False):
    m=read(mapping,MAP);cells={}
    for panel,b,width,order,x,a in serial_rosters(regression,confirmation):
        fixed=a[2:,16:].sum(axis=1);cell={};gpu=_tiers(order,width)==1
        for kind in ('prefix','joint'):
            entry=m['maps'][b+'/'+kind]
            dest=np.frombuffer(bytes.fromhex(entry['dest']),'u1').reshape(24,32)
            tails=np.frombuffer(bytes.fromhex(entry['tails']),bool).reshape(24,32)
            used=int((dest==2).sum())*1277952+int(tails.sum())*(458752+8192)
            require(np.array_equal(dest==1,gpu) and used==entry['charged']<=24*2*width*1277952
                    and (kind=='joint' or not tails.any()),'wrong layout')
            steps=np.stack([layout_steps(r,dest,tails) for r in x])
            require(np.array_equal(steps[...,2],a[...,2]),'different submitted H2D')
            cand=steps[2:,16:].sum(axis=1)
            cell[kind]=dict(fixed=fixed.sum(axis=0).tolist(),candidate=cand.sum(axis=0).tolist(),
                            per_request_file=np.stack((fixed[:,1],cand[:,1]),axis=1).tolist(),
                            wins=int((cand[:,1]<fixed[:,1]).sum()),advance=passes(fixed,cand))
        cells[panel+'/'+b]=cell
        if hindsight:
            common=np.array(optimal_file(x[2:],order,width))
            individual=np.array([optimal_file(y[None],order,width)[0] for y in x[2:]])
            require(np.all(individual<=common) and np.all(individual<=fixed[:,1])
                    and common.sum()<=fixed[:,1].sum(),'optimum exceeds feasible physical map')
            for kind in ('prefix','joint'):
                learned=np.asarray(cell[kind]['per_request_file'])[:,1]
                require(np.all(individual<=learned) and common.sum()<=learned.sum(),'impossible minimum')
            cell['hindsight']=dict(common=common.tolist(),individual=individual.tolist())
    return dict(scope='offline file and H2D replay; not physical latency',mapping=MAP,sources=PINS,cells=cells,
                advance={k:all(c[k]['advance'] for c in cells.values()) for k in ('prefix','joint')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('mapping','regression','confirmation'):p.add_argument(k,type=Path)
    p.add_argument('--hindsight',action='store_true')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
