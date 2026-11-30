"""The witness shares the child cgroup; record rc and counters even if the child is killed."""
import json
from pathlib import Path
import subprocess
import sys
import time
from budget_scope import cgroup
from harpq.qsmall import attempt_status

def observe(argv,request):
    from harpq.anchor_wire import score_events
    raw=dict(request=request,launch=time.monotonic_ns(),events=[])
    with subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        proc.stdin.write(request.encode("ascii"));proc.stdin.close()
        for line in proc.stdout:
            received=time.monotonic_ns()
            if len(raw["events"])>32 or len(line)>256 or not line.endswith(b"\n"):
                proc.kill();raise ValueError("invalid stream framing")
            raw["events"].append([line.decode("ascii").rstrip("\n"),received])
        raw["rc"]=proc.wait()
    if not raw["rc"]:
        try:raw["scores"]=score_events(raw["launch"],raw["events"],request,"own")
        except ValueError as e:raw["observation_error"]=str(e)
    return raw

def supervise(gib,out,argv,*,wire=False):
    cg=cgroup(gib)
    def save(name,r):
        with (out/name).open("x") as f:json.dump(r,f,sort_keys=True)
    def events():
        return {k:int(v) for k,v in (x.split() for x in (cg/"memory.events").read_text().splitlines())}
    initial=events()
    begin=dict(scope=cg.name,begin=time.monotonic_ns(),cap=int((cg/"memory.max").read_text()),
               swap=int((cg/"memory.swap.max").read_text()))
    save("scope-start.json",dict(**begin,events=initial))
    if wire:
        observation=observe(argv,sys.stdin.read(2048))
        save("stream.json",observation);rc=observation["rc"] or int("observation_error" in observation)
    else:rc=subprocess.run(argv,stdin=subprocess.DEVNULL).returncode
    delta={k:v-initial[k] for k,v in events().items()}
    save("scope-end.json",dict(**begin,end=time.monotonic_ns(),rc=rc,peak=int((cg/"memory.peak").read_text()),
                              events=delta,status=attempt_status(rc,delta)))
    return int(rc!=0)

if __name__=="__main__":
    wire=sys.argv[3]=="--wire"
    sys.exit(supervise(int(sys.argv[1]),Path(sys.argv[2]),sys.argv[4 if wire else 3:],wire=wire))
