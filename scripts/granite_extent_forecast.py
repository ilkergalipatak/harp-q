"""Replay existing frame reads; never infer elapsed time or issue model I/O."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_granite_control import require
from granite_workload_report import run
from harpq.granite_extent import span


def forecast(root,ledger,tight):
    qualified=run(root,ledger,False,tight=tight)
    require(qualified["traffic"]["pass"],"unqualified workload")
    arm="frequency1" if tight else "frequency2"
    folder=("q-" if tight else "norm-")+arm
    geometry={(p,t,d):span(part,t,d) for p,part in enumerate(("input","output"))
              for t in range(3) for d in (3,4)}
    per=[]
    for wave in range(2):
        path=root/f"{folder}-{wave}"/"io.txt"
        requests=np.loadtxt(path,dtype=np.int64).reshape(10,7,384,8)[2:]
        for tr in requests:
            steps=[]
            for token in tr:
                counts=np.zeros(4,dtype=np.int64)
                for _,_,p,want,actual,file,h2d,tier in token:
                    off,n,h,stages=geometry[p,tier,want]
                    require(actual==want and (file,h2d)==(n,h) and not (off%4096 or n%4096),
                            "actual read/transfer differs from contiguous geometry")
                    counts+=(stages,int(n>0),n,h)
                steps.append(counts)
            steps=np.stack(steps)
            require(steps.sum(0)[2:].tolist()==qualified["arms"][arm]["file_h2d"][len(per)],
                    "prompt totals differ from the complete audit")
            per.append(steps)
    data=np.stack(per)
    return dict(fields=["legacy_stage_reads","proposed_extent_reads","same_file_bytes","same_h2d_bytes"],
                per_prompt_decode=data[:,4:].sum(1).tolist(),all=data.sum(axis=(0,1)).tolist(),
                decode=data[:,4:].sum(axis=(0,1)).tolist(),decode_positions=48)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("ledger",type=Path);p.add_argument("--tight",action="store_true")
    a=p.parse_args();print(json.dumps(forecast(a.root,a.ledger,a.tight),sort_keys=True))
