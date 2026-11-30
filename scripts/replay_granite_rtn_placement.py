"""No new tokens, scores or model tensors; verify same routes before the cache forecast."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from audit_granite_rtn_mixed import PINFILE
from audit_granite_selected import data
from harpq.granite_selected import replay_choices
from harpq.granite_rtn_placement import ordering,replay


def audit(root):
    pins={p:h for h,p in (l.split() for l in PINFILE.read_text().splitlines())}
    panels={}
    for p in ("A","B"):
        k=f"rtn-mixed-v1/dynamic-{p}";r=read(root/k/"result.json",pins[k+"/result.json"])
        with data(root/k/"witness.npz",r["witness"]) as f:
            ordered=f["ordered"];require(ordered.shape==(4096,24,8),"wrong population")
            replay_choices(ordered,f["applied"],"dynamic",np.zeros((24,32),int))
        panels[p]=ordered.reshape(64,64,24,8)
    gen=np.random.default_rng(620417);random=np.stack([gen.permutation(32) for _ in range(24)])
    res={};passed=True
    for p,other in (("A","B"),("B","A")):
        plan=ordering(panels[other]);trace=panels[p];zero=replay(trace,plan,0,0)
        require((zero["file"],zero["h2d"])==(4096*291*(1<<20),4096*252*(1<<20)),"zero-cache control")
        cells={}
        for g,h in ((2,4),(4,8)):
            a,b=(replay(trace,m,g,h) for m in (plan,random))
            require(all(a[k]==b[k] for k in ("requests","gpu_budget","ram_budget")),"unequal capacities")
            ok=all(a[k]<min(b[k],zero[k]) for k in ("file","h2d"));passed &= ok
            cells[f"{g}+{h}"]=dict(frequency=a,seeded=b,pass_both=ok)
        res[p]=dict(zero=zero,cells=cells)
    return dict(panels=res,pass_all=passed,simulated=True,tokens_per_panel=4096,seed=620417)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True))
