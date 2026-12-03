"""Same table, same gate/up disk capacity and same GPU quota."""
import json
from pathlib import Path
import numpy as np
from middle_disk_frontier import flat_views
from audit_middle_purchase import checked,prices
from middle_language import table


def run():
    same=checked(Path("same-table.json"),"cb9d6d4ab182517e4583ac4e15c9460de0c2a4e40be5665b454aef58a919dd02")
    plan=checked(Path("budget.json"),"74dd715a90b38d03c70cf2e288520ab240a900fb59e05438b8e39465ad67b54c")
    w,_,s,low=prices();s=s.ravel();low=low.ravel();out={}
    for arm, v in same.items():
        fixed=table(arm,plan).ravel()
        cap=v["progressive_gate_pack"];native=32768+int(s.sum())
        options=[(int(i),int(low[i]),int(s[i]-low[i])) for i in np.flatnonzero((~fixed)&(s>low))]
        gain,used,ids=flat_views(s.size,cap-native,options)
        flat=w["flat"]-gain
        out[arm]=dict(cap=cap,flat_high_pack=native,slack=cap-native,variants=ids,
                      minimum_variant=min(v[1] for v in options),used=native+used,flat_request=flat,
                      progressive_request=v["progressive_request"],saving=1-v["progressive_request"]/flat)
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require assertions")
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
