"""Offline CPU replay of the full-model Oracle interventions and native controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV
from harpq.granite_route_probe import PINS,summarize,validate_counts
from harpq.integrity import sha256_file


def audit(root,pin):
    z=read(root/"result.json",pin)
    require((z["gpu"],z["panel"],z["controls"])==(GPU,DEV,PINS),"wrong run or control")
    validate_counts(z["positions"],z["same_sets"])
    path=root/"loss.npz"
    require(sha256_file(path)==z["loss"],"wrong losses")
    with np.load(path,allow_pickle=False) as f:
        scores={k:f[k] for k in f.files}
    for k in PINS:
        archive=root.parent/"dev"/("bf16" if k=="bf16" else "legacy6")/"quality.npz"
        require(sha256_file(archive)==PINS[k],"wrong archived baseline")
        with np.load(archive,allow_pickle=False) as f:
            require(np.array_equal(f["loss"],scores[k]),"baseline scores changed")
    return summarize(scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pin")
    a=p.parse_args();print(json.dumps(audit(a.root,a.pin),sort_keys=True,allow_nan=False))
