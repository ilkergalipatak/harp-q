"""Check an exploratory full-model 2x2 against the already archived full-up endpoint."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from harpq.qlang import PINS,diagnostic_depth,factor_effects
from harpq.mixtral_wsl import verify_admission
from audit_qlang import read,require,MANIFEST,GPU

EXTERNAL="02e43eaee79e2d586a3ba557d1c23acc9d03468ea3cd2768886122a9f890dd0e"
HELD=("8bd06b43b1be2dd08f53c52c9b812924baab7d18e3fefbccd30b2d84454788cf",
      "30901f40af834b2dd85c9e83684ac5883a6cfd810338124c67ad9d1c549dd082")

def audit(root,anchor,pins):
    index=read(anchor/"packs/manifest.json",MANIFEST)["matrices"];out={}
    external=read(root/"external/result.json",EXTERNAL)
    for job,h,before in zip(("wiki","play"),pins,HELD,strict=True):
        r=read(root/("diag-"+job)/"result.json",h)
        check=read(root/job/"result.json",before)["arms"]["full"]
        require(r["job"]=="diag-"+job and r["panel"]==PINS[job] and r["manifest"]==MANIFEST and r["gpu"]==GPU)
        verify_admission(GPU,r["idle"])
        wins={};bills={}
        for arm,row in r["arms"].items():
            wins[arm]=np.asarray(row["windows"]);n=sum(sum(m["size"][:diagnostic_depth(k,arm)]) for k,m in index.items())
            require(wins[arm].shape==(64,) and abs(wins[arm].mean()-row["nll"])<1e-12 and
                    row["selections"]=={} and row["calls"]==224 and row["actual_file_bytes"]==n)
            bills[arm]=n
        require(np.array_equal(check["windows"],wins["control"]) and bills["control"]==check["actual_file_bytes"])
        out[job]=factor_effects(wins,external["results"][job]["windows"])
        out[job]["extra_file_bytes_per_pass"]={k:v-bills["control"] for k,v in bills.items()}
    return out

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path);p.add_argument("anchor",type=Path);p.add_argument("pins",nargs=2)
    a=p.parse_args();print(json.dumps(audit(a.study,a.anchor,a.pins),sort_keys=True,allow_nan=False))
