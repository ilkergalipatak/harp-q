"""CPU replay of matched input IDs, logit hashes and real read bills before timing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_selected import data
from harpq.granite_selected import check_io,clock_cells,replay_choices

DYNAMIC="9844c5344600f75f171a5fdbf6a0e8813a45821427fa9fa348352fa50f40105e"


def audit(root,pins,group32=False):
    if group32:
        from audit_granite_rtn_mixed import MANIFEST
        from harpq.granite_rtn_wire import projection_bill as pricing
        old=root.parent/"rtn-mixed-v1/dynamic-G";pin="dc17d5c8729d51eb8256c402580a1997c6af0a9fcb92bf04de0699efccc9fb3c"
    else:old=root.parent/"selected-residual-v1/dense-dynamic";pin=DYNAMIC
    dense=read(old/"result.json",pin);x=data(old/"greedy.npy",dense["greedy"])
    dyn=np.array([sha256(row.tobytes()).hexdigest() for row in x]).reshape(2,7).tolist()
    ids=np.asarray(dense["inputs"]).reshape(2,7).tolist()
    require([len(r) for r in dense["generated"]]==[4,4] and
            all(req[4:]==generated[:3] for req,generated in zip(ids,dense["generated"],strict=True)),
            "incorrect prompt/decode boundary")
    times=[];bills={};seen={}
    for period,pin in zip(range(-1,4),pins,strict=True):
        r=read(root/f"p{period}"/"result.json",pin)
        if group32:require((r.get("codec"),r.get("manifest"))==("HQRG3201",MANIFEST),"wrong timed codec")
        else:require("codec" not in r,"unexpected clock format")
        policy="dynamic" if period in (0,3) else "w8"
        require((r["policy"],r["period"],r["gpu"],r["inputs"])==(policy,period,GPU,ids)
                and len(r["witness"])==2,"wrong arm, device or history")
        if period==-1:
            require(not r["ns"] and r["warmup"]==0,"clocked dense oracle")
            w8=[req["logits"] for req in r["witness"]];continue
        require(r["warmup"]==1 and np.asarray(r["ns"]).shape==(4,2,7),"wrong clock window")
        times.append(r["ns"])
        if policy in seen:require(seen[policy]==r["witness"],"different request across periods")
        seen[policy]=r["witness"]
        for j,req in enumerate(r["witness"]):
            require(req["logits"]==(dyn if policy=="dynamic" else w8)[j],"timed logits changed")
            routes=np.asarray(req["ordered"])
            high=replay_choices(routes,np.asarray(req["applied"]),policy,np.zeros((24,32),dtype="i8"))
            require(routes.shape==(7,24,8) and len(req["io"])==24,"incomplete timing proof")
            totals=np.zeros((7,2),dtype="i8")
            for l,pair in enumerate(req["io"]):
                require(len(pair)==2 and all(len(p)==7 for p in pair),"missing matrix trace")
                for t in range(7):
                    totals[t]+=check_io(routes[t,l],high[t,l],[p[t] for p in pair],quota=2 if policy=="dynamic" else 8,
                                        **(dict(pricing=pricing) if group32 else {}))
            require(np.all(totals==totals[0]) and (policy not in bills or bills[policy]==totals[0].tolist()),
                    "inconsistent physical byte bill")
            bills[policy]=totals[0].tolist()
    cells,passed=clock_cells(np.asarray(times)/1e6)
    return dict(cells=cells,pass_two_requests=passed,expert_file_and_h2d=bills,pins=pins,
                physical_timed_forwards=224,physical_warmup_forwards=56,cache_bytes=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs=5)
    p.add_argument("--group32",action="store_true")
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins,a.group32),sort_keys=True,allow_nan=False))
