"""Check the equal-budget tail-for-prefix counterfactual on two sealed route tapes."""
import argparse
import json
from pathlib import Path
import numpy as np
from admit_granite_gate8_clock import replay
from audit_granite_native_cache import SLOTS
from audit_marian_bands import read,require
from harpq.granite_prompt_slots import bill,passes
from harpq.granite_retained_suffix import charge,suffix_bill
from harpq.integrity import sha256_file
from screen_granite_prompt_slots import PINS,measured


def serial_rosters(regression,confirmation):
    for panel,d in [('regression',regression),('confirmation',confirmation)]:
        qualified,_=replay(d,PINS[panel],panel=='confirmation');require(qualified['exact'],'unqualified reference')
        order=read(d/'evidence/ranks.json',SLOTS)['frequency']
        for b,width in [('tight',1),('wide',2)]:
            key=b+'/q-serial';w=qualified['workers'][key];folder=d/key
            p=read(folder/'period.json',w['period'])
            require(sha256_file(folder/'routes.bin')==p['routes'] and sha256_file(folder/'io.txt')==p['io'],'bad tape')
            x=np.fromfile(folder/'routes.bin','<i4').reshape(10,64,24,8)
            a=measured(np.loadtxt(folder/'io.txt',dtype='i8').reshape(10,64,24,8,2,8))
            require(np.array_equal(np.stack([bill(r,order,width,'fixed') for r in x]),a)
                    and a[2:,16:].sum(axis=(0,1)).tolist()==w['decode_reads_file_h2d'],'incorrect physical bill')
            yield panel,b,width,order,x,a


def audit(regression,confirmation):
    cells={}
    for panel,b,width,order,x,a in serial_rosters(regression,confirmation):
        swap=np.stack([suffix_bill(r,order,width) for r in x])
        require(np.array_equal(swap[...,2],a[...,2]),'different H2D')
        oracle=np.stack([suffix_bill(r,order,width,oracle=True) for r in x])
        fixed=a[2:,16:].sum(axis=1);cand=swap[2:,16:].sum(axis=1);floor=oracle[2:,16:,1].sum(axis=1)
        require(np.all(floor<=cand[:,1]),'invalid bound')
        cells[panel+'/'+b]=dict(fixed=fixed.tolist(),exchange=cand.tolist(),oracle_file=floor.tolist(),
            totals=[fixed.sum(axis=0).tolist(),cand.sum(axis=0).tolist(),int(floor.sum())],
            file_wins=int((cand[:,1]<fixed[:,1]).sum()),advance=passes(fixed,cand))
    return dict(scope='guest bytes, fixed donor; simulation, not a latency test',per_layer_bytes=charge(),
                sources=PINS,cells=cells,advance=all(r['advance'] for r in cells.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('regression','confirmation'):p.add_argument(k,type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
