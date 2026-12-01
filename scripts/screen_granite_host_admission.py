"""Require fixed slots to match the actual GPU bill before comparing RAM admission."""
import argparse
import json
from pathlib import Path
import numpy as np
from admit_granite_gate8_clock import replay
from audit_granite_native_cache import SLOTS
from audit_marian_bands import read,require
from harpq.granite_host_admission import route_bills
from harpq.granite_prompt_slots import passes
from harpq.integrity import sha256_file
from screen_granite_prompt_slots import PINS,measured


def audit(regression,confirmation,followup=False):
    cells={}
    for panel,d in [('regression',regression),('confirmation',confirmation)]:
        primary,_=replay(d,PINS[panel],panel=='confirmation');require(primary['exact'],'failed model control')
        order=read(d/'evidence/ranks.json',SLOTS)['frequency']
        for b,width in [('tight',1),('wide',2)]:
            name=b+'/q-serial';parent=primary['workers'][name];folder=d/name;r=read(folder/'period.json',parent['period'])
            require(sha256_file(folder/'routes.bin')==r['routes'] and sha256_file(folder/'io.txt')==r['io'],'wrong trace')
            x=np.fromfile(folder/'routes.bin','<i4').reshape(10,64,24,8)
            actual=measured(np.loadtxt(folder/'io.txt',dtype='i8').reshape(10,64,24,8,2,8))
            result={}
            for policy in (['fixed','lru','protected','oracle'] if followup else ['fixed','lru']):
                steps=np.stack([route_bills(ids,order,width,policy) for ids in x])
                require(np.array_equal(steps,actual) if policy=='fixed' else np.array_equal(steps[...,2],actual[...,2]),
                        'physical fixed budget or unchanged H2D not reproduced')
                result[policy]=steps[2:,16:].sum(axis=1)
            fixed,lru=result['fixed'],result['lru']
            require(fixed.sum(axis=0).tolist()==parent['decode_reads_file_h2d'],'wrong scored rows')
            cells[panel+'/'+b]=dict(totals={k:v.sum(axis=0).tolist() for k,v in result.items()},
                requests={k:v.tolist() for k,v in result.items()},fixed_wins=int(np.sum(fixed[:,1]<lru[:,1])),
                lru_wins=int(np.sum(lru[:,1]<fixed[:,1])),fixed_pass=passes(lru,fixed),lru_pass=passes(fixed,lru))
            if followup:
                require(all(np.all(result['oracle'][:,1]<=result[p][:,1]) for p in ('fixed','lru','protected')),
                        'feasible cache beats optimistic bound')
                cells[panel+'/'+b]['protected_pass']=passes(fixed,result['protected'])
    return dict(scope='counterfactual; expert reads/file/H2D only',sources=PINS,cells=cells,
                consistent_fixed=all(v['fixed_pass'] for v in cells.values()),
                consistent_lru=all(v['lru_pass'] for v in cells.values()),
                **({'advance_protected':all(v['protected_pass'] for v in cells.values())} if followup else {}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('regression',type=Path);p.add_argument('confirmation',type=Path);p.add_argument('--followup',action='store_true')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
