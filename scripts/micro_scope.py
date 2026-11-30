"""The witness shares the child cgroup; record rc and counters even if the child is killed."""
import json
from pathlib import Path
import subprocess
import sys
import time
from budget_scope import cgroup
from harpq.qsmall import attempt_status

def supervise(gib,out,argv):
    cg=cgroup(gib)
    def save(name,r):
        with (out/name).open("x") as f:json.dump(r,f,sort_keys=True)
    def events():
        return {k:int(v) for k,v in (x.split() for x in (cg/"memory.events").read_text().splitlines())}
    initial=events()
    begin=dict(scope=cg.name,begin=time.monotonic_ns(),cap=int((cg/"memory.max").read_text()),
               swap=int((cg/"memory.swap.max").read_text()))
    save("scope-start.json",dict(**begin,events=initial))
    rc=subprocess.run(argv,stdin=subprocess.DEVNULL).returncode
    delta={k:v-initial[k] for k,v in events().items()}
    save("scope-end.json",dict(**begin,end=time.monotonic_ns(),rc=rc,peak=int((cg/"memory.peak").read_text()),
                              events=delta,status=attempt_status(rc,delta)))
    return int(rc!=0)

if __name__=="__main__":sys.exit(supervise(int(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]))
