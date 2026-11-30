"""No new model reads: price causal file permutations and 14 MiB retention on archived IDs."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_qcompact import archive,read,MAP
from audit_qscan import PRIOR
from harpq.lazy_experts import bound_bytes
from harpq.qscan import layout_screen

def screen(root,maps):
    ref=read(root/"result.json",PRIOR);out={}
    with np.load(BytesIO(bound_bytes(maps,MAP,2<<20)),allow_pickle=False) as z:s=z["s"]
    if s.shape!=(32,924):raise ValueError("unexpected train map")
    for k,p in ref["panels"].items():
        _,c=archive(root/(k+".npz"),p["archive"]);layers=[layout_screen(c[:,i],s[i],3584,112) for i in range(32)]
        # Per-token sums across all layers, then the same frozen warm window as physical clocks.
        out[k]={key:np.stack([layer[key] for layer in layers]).sum(0)[4:].mean(0).tolist() for key in layers[0]}
    return out

if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("previous",type=Path);p.add_argument("maps",type=Path);a=p.parse_args()
    print(json.dumps(screen(a.previous,a.maps),sort_keys=True,allow_nan=False))
