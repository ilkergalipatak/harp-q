"""Validate two executions of every original group-development arm; do not pool them."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require,GPU
from audit_granite_dev import GROUP_ARMS,GROUP_DEV,audit
from harpq.granite_dev_replay import check_repeat
from harpq.integrity import sha256_file


def replay(root,pins):
    first,second=pins[:6],pins[6:]
    for arm,p,q in zip(GROUP_ARMS,first,second,strict=True):
        arrays=[]
        for sub,pin in (("a",p),("b",q)):
            d=root/sub/arm;r=read(d/"result.json",pin)
            path=d/"quality.npz"
            require((arm,GROUP_DEV,GPU,True)==(r["arm"],r["panel"],r["gpu"],r["deterministic"])
                    and sha256_file(path)==r["quality"],"wrong repeat")
            with np.load(path,allow_pickle=False) as f:arrays.append({k:f[k] for k in f})
        check_repeat(*arrays)
    # Standard pre-registered tests; the second run verifies numerical reproducibility only.
    report=audit(root/"a",first,True)
    report["repeat_pins"]=second;report["repeat_targets_per_arm"]=4096
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs=12)
    a=p.parse_args();print(json.dumps(replay(a.root,a.pins),sort_keys=True,allow_nan=False))
