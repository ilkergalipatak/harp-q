"""Witness the same kernel limits and lifetime peak around either complete worker."""
import json
from pathlib import Path
import subprocess
import sys
try:
    from harpq.reclaim_trial import LIMITS,scope_result
except ModuleNotFoundError as exc:
    if exc.name!="harpq.reclaim_trial":raise
    from reclaim_trial import LIMITS,scope_result


def snapshot():
    path=next(l[3:] for l in Path("/proc/self/cgroup").read_text().splitlines() if l.startswith("0::"))
    cg=Path("/sys/fs/cgroup")/path.lstrip("/")
    return dict(scope=cg.name,limits=[int((cg/k).read_text()) for k in ("memory.high","memory.max","memory.swap.max")],
                peak=int((cg/"memory.peak").read_text()),
                events={k:int(v) for k,v in (l.split() for l in (cg/"memory.events").read_text().splitlines())})


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    before=snapshot()
    scope_result(before,before)
    with open("scope.json","x") as f:
        status=subprocess.run(sys.argv[1:]).returncode
        after=snapshot()
        json.dump(dict(before=before,after=after,status=status),f,sort_keys=True)
    scope_result(before,after)
    raise SystemExit(status)
