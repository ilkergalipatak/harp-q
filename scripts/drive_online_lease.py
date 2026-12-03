"""Reveal each grant only after READY. No future grants or seed in worker arguments."""
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import secrets
import subprocess
import sys

from online_middle_lease import edge_walk


def record(path,value):
    with path.open("x") as f: print(json.dumps(value,sort_keys=True),file=f)


def main():
    out=Path(os.environ["OUT"])
    pin=sha256((out/"source.sha256").read_bytes()).hexdigest()
    seed=secrets.token_hex(32);rng=Random(seed)
    grants=edge_walk(rng);order=["split","seekable"];rng.shuffle(order)
    record(out/"commitment.json",dict(source=pin,draw=sha256(seed.encode("ascii")).hexdigest()))
    for arm in order:
        cmd=["systemd-run","--user","--scope","--quiet","-p","MemoryMax=4G","-p","MemorySwapMax=0",
             "--",sys.executable,"-u",str(out/"run_online_lease.py"),arm]
        with (out/f"{arm}.err").open("x") as err,(out/f"{arm}.log").open("x") as log:
            with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1) as proc:
                for j,grant in enumerate(grants):
                    line=proc.stdout.readline().strip()
                    if line!=f"READY {j}":raise RuntimeError(f"{arm} missing READY {j}: {line!r}")
                    print(line,file=log,flush=True)
                    proc.stdin.write(f"{grant}\n");proc.stdin.flush()
                    line=proc.stdout.readline().strip();parts=line.split()
                    if parts[:3]!=["DONE",str(j),str(grant)] or len(parts)!=4 or int(parts[3])<=0:
                        raise RuntimeError(f"{arm} did not finish {j}: {line!r}")
                    print(line,file=log,flush=True)
                proc.stdin.close()
                if proc.wait()!=0:raise RuntimeError(f"{arm} worker failed")
    record(out/"draw.json",dict(seed=seed,order=order,grants=grants,source=pin,
           receipts={a:sha256((out/f"live-{a}.json").read_bytes()).hexdigest() for a in order}))


if __name__=="__main__":main()
