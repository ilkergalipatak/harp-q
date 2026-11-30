"""Fresh masked workers; never give the candidate the control's scores or generated tokens."""
import argparse
from pathlib import Path
import subprocess
import sys


def jobs():
    for row in range(4):
        for history in (("common","own") if row%2 == 0 else ("own","common")):
            modes = [(2,"ahead"), (4,"dense"), (4,"ahead")]
            for gib, arm in (modes if (row+(history=="own"))%2 == 0 else reversed(modes)):
                yield row, history, gib, arm


def launch(a):
    r, q = a.parent, a.study
    cert, panel, src = a.packs.parent/"out/certify/result.json", q/"panel/ids.npy", q/"src"
    for row, history, gib, arm in jobs():
        out = q/"out"/f"r{row}-{history}-{gib}-{arm}"
        out.mkdir(mode=0o700)
        cmd = ["systemd-run","--user","--quiet","--scope","-p",f"MemoryMax={gib}G","-p","MemorySwapMax=0","--",
               "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",r]
        for path in (Path(sys.prefix),r/"lib",src,a.packs,cert,panel,a.lib,a.kernel):
            cmd += ["--ro-bind",path,path]
        for path in (q/"tmp",out,Path.home()/".cache/harpq-gpu-locks"):
            cmd += ["--bind",path,path]
        cmd += ["--chdir",src,"--",sys.executable,"-u","scripts/run_k_request.py",r,a.packs,cert,panel,
                a.lib,out,a.kernel,*a.hidden,"--gib",str(gib),"--arm",arm,"--row",str(row),"--fresh-history",history]
        print("START",out.name,flush=True)
        with (out/"log").open("x") as log:
            subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
        print("DONE",out.name,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("parent","study","packs","lib","kernel"):
        p.add_argument(n,type=Path)
    p.add_argument("hidden",nargs=3,type=Path)
    launch(p.parse_args())
