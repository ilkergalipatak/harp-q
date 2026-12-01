"""Re-read the two sealed MC1 development selectors; no new run or external decision."""
import argparse
import json
from pathlib import Path
from audit_micro_teacher import ledger,read,require
from audit_micro_wire import GPU,MAP,verify_admission
from harpq.down_generation import PACK
from harpq.mc1_selector_contrast import development
from harpq.physical_cohort import prompt_pins

SCORES='29e3bd31551774c599b795a00ac62e6506cb2a80df9379fbb0f9b0ab93a13529'
OLD='ea40796c07756509ad7050829a7edba84661cd1a8668af14fc0ab66efcfd2d06'


def audit(d):
    old=read(d/'verified.json',OLD);pins=ledger(d/'scores.sha256',SCORES)
    require(old['advance'] and old['pack']==pins['pack/manifest.json']==PACK and old['scores']==SCORES)
    r=read(d/'cells/result.json',pins['cells/result.json']);verify_admission(GPU,r['idle'])
    require((r['role'],r['mode'],r['gpu'],r['map'],r['pack'],r['panel'])==
            ('down','cells',GPU,MAP,PACK,prompt_pins('dev')[0]))
    require(r['down_depths']['micro']==r['down_depths']['staticmicro']==old['down_depths'] and
            [b['arm'] for b in r['batches']]==['staticmicro','micro'])
    for b in r['batches']:
        require(b['calls']==224 and b['dense_file_bytes']==old['aligned_bytes_per_forward'] and
                set(b['selections'])==set(map(str,range(32))) and
                all(s['pages']==64*64*472 for s in b['selections'].values()))
    return dict(scores=SCORES,record=pins['cells/result.json'],pack=PACK,panel=r['panel'],targets=4096,
                external=False,timing=False,**development(r['windows']['micro'],r['windows']['staticmicro']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('down',type=Path)
    print(json.dumps(audit(p.parse_args().down),sort_keys=True,allow_nan=False))
