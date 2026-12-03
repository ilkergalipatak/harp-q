"""Describe previously sealed fit choices only; never open a target or error file."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import numpy as np

from price_online_lease import COMMON,PLAN,catalog,checked
from protected_wire_limit import price_mask

MASK="f0b5ccc502e2ef02346bb156bbe929224e05aef8e8428690ebe4ccd8f9f20105"
POLICY="499b425d73d814ec330f0cf2c220e2b976a271859f41834ff8c9e90766f3d05b"
SEEK="85f6942d1a50b1e1fbe5ae078748c4c8d72e1589e6bd711825818ba5311bdaea"
BOUND="1e53d5e2065e6f16040dfca66b47812e1c47027130041be9914ba26e08ed0629"


def run(proof,fit,jit):
    b=checked(proof,BOUND)
    p=checked(fit/"policy.json",POLICY)
    raw=(fit/"mask.npy").read_bytes()
    if sha256(raw).hexdigest()!=MASK or p["mask"]!=MASK or p["admitted"] or p["scored"]:
        raise ValueError("not the frozen unscored rehearsal")
    arr=np.load(BytesIO(raw),allow_pickle=False)
    if arr.dtype!=bool or arr.shape!=(1024,32,14):
        raise ValueError("wrong old decision grid")
    bundled=set(checked("../budget.json",PLAN)["dual"]["group_ids"])
    index,t=catalog("seekable")
    base=COMMON+index+sum(t[k,0][1] for k in range(448))
    if base!=b["seek_base"] or b["quotas"]!=[84,133]:
        raise ValueError("wrong budget")
    fees=[None if k in bundled else t[k,1][1] for k in range(448)]
    rows=[price_mask(m.ravel().tolist(),fees,14,b["quotas"],base) for m in arr]
    for count,n in rows:
        j,lo,hi=b["seek_bytes_by_miss"][count]
        if j!=count or not lo<=n<=hi:
            raise ValueError("observed invoice is outside the physical envelope")
    rec=checked(jit/"control"/"seek.json",SEEK)["records"]
    if [r["pos"] for r in rec]!=[0,511,512,1023]:
        raise ValueError("wrong physical witness positions")
    for r in rec:
        count,n=rows[r["pos"]]
        if (count!=r["bill"]["separate_upgrades"] or n!=COMMON+r["bill"]["total"] or
                b["split"]!=COMMON+r["split_file"]):
            raise ValueError("does not reproduce an actual GPU-served fit position")
    def report(rr):
        n=len(rr)
        bill=sum(v for _,v in rr)
        return dict(n=n,miss_hist=sorted(Counter(k for k,_ in rr).items()),
                    lower_split=sum(v>b["split"] for _,v in rr),equal_split=sum(v==b["split"] for _,v in rr),
                    hits_percent={p:sum(100*(v-b["split"])>=int(p)*v for _,v in rr) for p in ("1","5")},
                    split=n*b["split"],seek=bill,traffic_gain_percent=100*(bill-n*b["split"])/bill)
    return dict(mask=MASK,bound=BOUND,physical_positions=4,fit_only=True,
                quality_scored=False,latency_measured=False,all=report(rows),
                halves=[report(rows[:512]),report(rows[512:])])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("catalog checks required")
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True))
