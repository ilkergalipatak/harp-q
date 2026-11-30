"""Counts only: replay already sealed teacher-forced choices, resetting each window."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.qregion import RegionState,MODES
from harpq.lazy_experts import bound_bytes
from qleaf_io_clock import PINS,PROOF


def archived(root,key):
    pos=("wiki","play").index(key)
    result=json.loads(bound_bytes(root/("read-"+key)/"result.json",PINS[3+pos],65536))
    ch=json.loads(bound_bytes(root/("choose-"+key)/"result.json",result["choices"],65536))
    raw=bound_bytes(root/("choose-"+key)/"w4.u16",ch["plans"]["4"],64*64*924*2)
    return np.sort(np.frombuffer(raw,"<u2").reshape(64,64,924),axis=-1)


def simulate(root):
    report={}
    for key in ("wiki","play"):
        arr=archived(root,key)
        for mib in (4,10):
            for mode in MODES:
                state=RegionState(mode,mib*256)
                bill=hits=calls=0
                for seq in arr:
                    state.reset()
                    for ids in seq:
                        p=state.plan(ids);state.commit(p)
                        bill+=sum((b-a)*65536 for a,b in p.spans)
                        hits+=p.hits;calls+=len(p.spans)
                report[f"{key}-{mib}-{mode}"]=dict(positions=4096,file=bill,hits=hits,calls=calls)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    print(json.dumps(simulate(p.parse_args().root),sort_keys=True))
