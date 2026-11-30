"""Compare whole-request fixed physical bills with two independent offline lower bounds."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_granite_control import read, require
from audit_granite_native_cache import SLOTS
from harpq.granite_residence_floor import marginal_floor
from harpq.granite_rtn_placement import replay

ORACLE="ef78ce309ea9776cfd54170c2ac09cdeb65d88cebdaa6033a46825f35b5fc336"
QUAL="4d3589b383f6ff0e4e3ee4030966e5202ff4f204025ce1282440c350da506a6c"


def study(root):
    ref=read(root/"oracle/oracle.json",ORACLE)
    actual=read(root/"compact-v1/qualification.json",QUAL)
    order=read(root.parent.parent/"rtn-cache-v1/ranks.json",SLOTS)["frequency"]
    routes=np.asarray([r["ordered"] for r in ref["witness"]])
    require(routes.shape==(18,32,24,8) and actual["distinct_scopes"]==8,"wrong study")
    x=routes[2:]
    cells={}
    for name,g in (("tight",1),("wide",2)):
        baseline=replay(x,order,g,2*g)
        bill=[baseline[k] for k in ("file","h2d")]
        phys=actual["budgets"][name]["qualification"]
        require(all(phys[a]["whole_file_h2d"]==bill for a in ("extents","stages")),"wrong physical baseline")
        floor=marginal_floor(x,g,2*g)
        lo=[floor[k] for k in ("file","h2d")]
        require(all(0<a<=b for a,b in zip(lo,bill,strict=True)),"floor above measured traffic")
        cells[name]=dict(measured_fixed=bill,floor=floor,gpu_slots=g,host_slots=2*g,
                         possible_fraction=[(b-a)/b for a,b in zip(lo,bill,strict=True)],
                         screen_pass=10*lo[0]<=9*bill[0] and 20*lo[1]<=19*bill[1])
    return dict(oracle=ORACLE,physical_reference=QUAL,ordering=SLOTS,requests=16,positions_per_request=32,
                joint_policy=False,forecast_only=True,screen_pass=all(c["screen_pass"] for c in cells.values()),cells=cells)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);a=p.parse_args()
    print(json.dumps(study(a.root),sort_keys=True,allow_nan=False))
