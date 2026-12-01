"""Reconcile fixed slots with sealed O_DIRECT evidence, then model one causal retag."""
import argparse
import json
from pathlib import Path
import numpy as np
from admit_granite_gate8_clock import replay
from audit_granite_native_cache import SLOTS
from audit_marian_bands import read,require
from harpq.granite_prompt_slots import bill,passes
from harpq.integrity import sha256_file

PINS={"regression":"b0f6fe75f9de4765c68bcde3913c5191d1f89c5a5904ae3588307d23ad199fd1",
      "confirmation":"380c75f391ad56020fc62e3d79c98ed473adfd8cb32b2206bd3fdd6744d70bef"}


def measured(raw):
    f,h=raw[...,5],raw[...,6]
    return np.stack((np.count_nonzero(f.sum(axis=-1),axis=(-1,-2)),
                     f.sum(axis=(-1,-2,-3)),h.sum(axis=(-1,-2,-3))),axis=-1)


def screen(d,panel):
    primary,_=replay(d,PINS[panel],panel=="confirmation")
    require(primary["exact"],"failed source qualification")
    order=read(d/"evidence/ranks.json",SLOTS)["frequency"]
    report={}
    for b,width in (("tight",1),("wide",2)):
        w=primary["workers"][b+"/q-serial"];base=d/b/"q-serial"
        r=read(base/"period.json",w["period"])
        for name,field in (("io.txt","io"),("routes.bin","routes")):
            require(sha256_file(base/name)==r[field],"changed physical worker tape")
        routes=np.fromfile(base/"routes.bin","<i4").reshape(10,64,24,8)
        physical=measured(np.loadtxt(base/"io.txt",dtype="i8").reshape(10,64,24,8,2,8))
        rows={};totals={}
        for policy in ("fixed","prompt","optimistic"):
            steps=np.array([bill(x,order,width,policy) for x in routes])
            if policy=="fixed":
                require(np.array_equal(steps,physical),"fixed simulation disagrees with real reads")
            require(np.array_equal(steps[:,:16],physical[:,:16]),"candidate changed prefill")
            rows[policy]=steps[2:,16:].sum(axis=1)
            totals[policy]=rows[policy].sum(axis=0)
        require(totals["fixed"].tolist()==w["decode_reads_file_h2d"],"changed decode population")
        for k in ("fixed","prompt"):
            require(np.all(rows[k][:,1:]>=rows["optimistic"][:,1:]),"impossible fixed-map byte bill")
        report[b]=dict(totals={k:v.tolist() for k,v in totals.items()},
            requests={k:v.tolist() for k,v in rows.items()},
            file_wins=int(np.sum(rows["prompt"][:,1]<rows["fixed"][:,1])),
            passes=passes(rows["fixed"],rows["prompt"]))
    return dict(panel=panel,source=PINS[panel],caps=report,passes=all(x["passes"] for x in report.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    p.add_argument("panel",choices=PINS);a=p.parse_args()
    print(json.dumps(screen(a.study,a.panel),sort_keys=True,allow_nan=False))
