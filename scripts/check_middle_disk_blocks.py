"""Post-build sensitivity: do ext4 extent blocks buy the flat side another/better view?"""
import json
from pathlib import Path
import numpy as np
from audit_middle_purchase import checked
from middle_disk_frontier import flat_views
from middle_language import table


def run():
    banks=checked(Path("banks.json"),"d7dfddcf424315deab74b6c5c93864b8e502cbb5066a2548ea21ff9653b3762d")
    rows=checked(Path("../../census.json"),"19c4033aa9f5cc26dfb065e00972014fc08e7ea3115210e2d9174c725689eab0")["records"]
    frontier=checked(Path("../../frontier.json"),"a27c66343483f89bb53d97be8b4ad0dbc260aa26eeb76aa92040169cccefe52d")
    plan=checked(Path("../budget.json"),"74dd715a90b38d03c70cf2e288520ab240a900fb59e05438b8e39465ad67b54c")
    mask=table("dual",plan).ravel()
    sizes={}; caps={}
    for arm,v in banks.items():
        sizes[arm]=sum((Path(arm)/n).stat().st_size for n in v["files"])
        caps[arm]=sum((Path(arm)/n).stat().st_blocks*512 for n in v["files"])
        assert (sizes[arm],caps[arm])==(v["total"],v["allocated"])
    logical=sizes["split"];common_cap=max(caps.values());candidates=[]
    p,m,_,s=np.array([r["lengths"] for r in rows]).T
    low=np.where((np.arange(448)//14)%2,p,p+m)
    for k in np.flatnonzero((~mask)&(low<s)):
        candidates.append((int(k),int(low[k]),int(s[k]-low[k])))
    high=32768+int(s.sum())
    # More generous than real ext4: charge the competitor ZERO allocation overhead.
    small=flat_views(448,logical-high,candidates);big=flat_views(448,common_cap-high,candidates)
    assert small==big and small[2]==[154] and high+small[1]==sizes["flat"]
    return dict(logical_cap=logical,shared_allocated_ceiling=common_cap,
                allocated_blocks_bytes=caps,overhead={k:caps[k]-v for k,v in sizes.items()},
                same_best_low_view=big[2],optimistic_flat_request=frontier["optimized"]["static"]-big[0])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
