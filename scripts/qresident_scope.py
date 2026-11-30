"""Small stdlib-only witness inside the external client's no-swap cgroup."""
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

def main(argv):
    rel=next(s[3:] for s in Path("/proc/self/cgroup").read_text().splitlines() if s.startswith("0::"))
    cg=Path("/sys/fs/cgroup")/rel.lstrip("/")
    def counter(file):return int((cg/file).read_text())
    cap,swap=counter("memory.max"),counter("memory.swap.max")
    if cap!=4<<30 or swap or not cg.name.startswith("run-"):raise ValueError("unbounded worker")
    begin=time.perf_counter_ns()
    subprocess.run(argv,check=True)
    elapsed=time.perf_counter_ns()-begin
    events=dict((k,int(v)) for k,v in (s.split() for s in (cg/"memory.events").read_text().splitlines()))
    print("HARPQ_SCOPE",json.dumps(dict(host_cap=cap,swap_cap=swap,host_peak=counter("memory.peak"),
        oom=events["oom"],oom_kill=events["oom_kill"],start_to_exit_ns=elapsed,
        child_input_blocks=resource.getrusage(resource.RUSAGE_CHILDREN).ru_inblock),sort_keys=True),file=sys.stderr)

if __name__=="__main__":main(sys.argv[1:])
