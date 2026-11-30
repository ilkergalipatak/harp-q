"""Offline CPU replay of the full-model Oracle interventions and native controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV
from harpq.granite_route_probe import PINS,summarize,validate_counts,same_control
from harpq.integrity import sha256_file


def audit(root,pin):
    z=read(root/"result.json",pin)
    require((z["gpu"],z["panel"],z["controls"])==(GPU,DEV,PINS),"wrong run or control")
    require(z["deterministic"] is True,"uncontrolled mixture reduction")
    validate_counts(z["positions"],z["same_sets"])
    path=root/"loss.npz"
    require(sha256_file(path)==z["loss"],"wrong losses")
    with np.load(path,allow_pickle=False) as f:
        scores={k:f[k] for k in f.files}
    for k in PINS:
        archive=root.parent/"dev"/("bf16" if k=="bf16" else "legacy6")/"quality.npz"
        require(sha256_file(archive)==PINS[k],"wrong archived baseline")
        check=root/(k+"-repeat.npz")
        require(sha256_file(check)==z["live_pins"][k],"wrong live control")
        with np.load(check,allow_pickle=False) as proof:
            ref=[proof[f"plain{i}"] for i in range(3)]
            same_control(ref,[proof[f"repeat{i}"] for i in range(3)])
        require(ref[0].shape==ref[1].shape==(64,64) and ref[2].shape==(64,24,64,8)
                and np.array_equal(ref[0],scores[k]),"control population mismatch")
        with np.load(archive,allow_pickle=False) as f:
            require(int((f["pred"]!=ref[1]).sum())==z["historical"][k]["changed_predictions"],
                    "incorrect historical drift accounting")
    return summarize(scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pin")
    a=p.parse_args();print(json.dumps(audit(a.root,a.pin),sort_keys=True,allow_nan=False))
