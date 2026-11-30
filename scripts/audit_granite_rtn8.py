"""Paired two-panel numerical endpoint check. Not formatted or measured packet I/O."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_selected import REF,data
from harpq.granite_dev_replay import check_repeat,both_margins

GROUP_REPORT="9aab1c11dea76a30132d9f7375edb49c07ecaedf4c44790fbc6ab17062eb9fe4"


def audit(root,pins):
    one=root.parent/"route-deterministic-v2"
    ctrl=read(one/"result.json",REF)
    with data(one/"bf16-repeat.npz",ctrl["live_pins"]["bf16"]) as f:a=f["plain0"]
    two=root.parent/"group-deterministic-v1"
    report=read(two/"audit.json",GROUP_REPORT)
    ctrl=read(two/"a/bf16/result.json",report["pins"][0])
    require((ctrl["arm"],ctrl["gpu"],ctrl["panel"],ctrl["deterministic"])==("bf16",GPU,GROUP_DEV,True),
            "wrong deterministic panel B baseline")
    with data(two/"a/bf16/quality.npz",ctrl["quality"]) as f:b=f["loss"]
    pairs={}
    for panel,pin,base,hashes in (("A",DEV,a,pins[:2]),("B",GROUP_DEV,b,pins[2:])):
        rows=[]
        for i,h in zip((1,2),hashes,strict=True):
            d=root/(panel+str(i));r=read(d/"result.json",h)
            require((r["gpu"],r["panel"],r["method"],r["deterministic"])==(GPU,pin,"RTN8-g32",True),
                    "wrong numerical reference")
            with data(d/"quality.npz",r["quality"]) as f:rows.append({k:f[k] for k in f})
        check_repeat(*rows);pairs[panel]=(rows[0]["loss"],base)
    return dict(**both_margins(pairs),pins=pins,targets_per_panel=4096,progressive=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs=4)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),sort_keys=True,allow_nan=False))
