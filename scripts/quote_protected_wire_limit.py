"""Read only pinned indexes and seven old G21 masks; no model weights, labels or timings."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from protected_wire_limit import envelope
from price_online_lease import COMMON, PLAN, catalog, checked

SPLIT_RECEIPT="efe50786b26c175ae871b774b78f0f2b9cb05c3bc0042fbadd978e83709e81ac"
SEEK_RECEIPT="556838d6b60c53cb9bb72b90ead67354f7ed443c0febf39b0e805701f38929ab"


def run(prior):
    si,s=catalog("split")
    ti,t=catalog("seekable")
    bundled=set(checked("../budget.json",PLAN)["dual"]["group_ids"])
    quotas=(84,133)
    fees=[[],[]]
    split=si+COMMON
    seek=ti+COMMON
    for k in range(448):
        family=k//14%2
        split+=s[k,0][1] + (0 if family else s[k,1][1])
        # Uniform price is essential: it makes split bytes independent of mask.
        if s[k,1 if family else 2][1]!=(1101824 if family else 987136):
            raise ValueError("split marginal price depends on group")
        seek+=t[k,0][1]
        fees[family].append(None if k in bundled else t[k,1][1])
    split+=sum(a*b for a,b in zip(quotas,(987136,1101824)))
    bounds=envelope(split,seek,fees,quotas)
    left=checked(prior/"split.json",SPLIT_RECEIPT)
    right=checked(prior/"seekable.json",SEEK_RECEIPT)
    traces=checked(prior/"split-trace.json",left["trace"])
    observed=[]
    for i,(trace,l,r) in enumerate(zip(traces,left["steps"],right["steps"],strict=True)):
        m={k for k,stage,_,_ in trace if k>=0 and stage==(1 if k//14%2 else 2)}
        if ([sum(k//14%2==p for k in m) for p in (0,1)]!=list(quotas) or
                sha256(bytes(k in m for k in range(448))).hexdigest()!=l["mask"] or r["mask"]!=l["mask"]):
            raise ValueError("G21 choices not reconstructed")
        extra=m-bundled
        total=seek+sum(t[k,1][1] for k in extra)
        if total!=COMMON+r["gates"]["total"] or split!=COMMON+l["gates"]["total"]:
            raise ValueError("catalog is inconsistent with actual old requests")
        _,lo,hi=bounds["seek_bytes_by_miss"][len(extra)]
        if not lo<=total<=hi:
            raise ValueError("observed traffic outside attainable bounds")
        observed.append(dict(pos=i,misses=len(extra),warm_seek_bytes=total))
    if len(observed)!=7 or len(bundled)!=217:
        raise ValueError("incomplete reference")
    return dict(split=split,seek_base=seek,common=COMMON,quotas=quotas,
                observed=observed,**bounds,latency_measured=False,quality_scored=False)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("catalog checks required")
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
