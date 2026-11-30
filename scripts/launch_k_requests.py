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


def series(a):
    if getattr(a,"streams",False):
        for rep in range(2):
            for i,(row,h) in enumerate(((0,"common"),(2,"own"))):
                for arm in (("pair","same") if (rep+i)%2==0 else ("same","pair")):
                    yield f"s{rep}-r{row}-{h}-4-{arm}",row,h,4,arm
        yield "profile-same-4",0,"common",4,"same-time"
    elif getattr(a,"transfer",False):
        for rep in range(2):
            for g in ((4,2) if rep==0 else (2,4)):
                for i,(row,h) in enumerate(((0,"common"),(2,"own"))):
                    for arm in (("ahead","pair") if (rep+i+g//2)%2==0 else ("pair","ahead")):
                        yield f"p{rep}-r{row}-{h}-{g}-{arm}",row,h,g,arm
        for g in (2,4):
            yield f"profile-{g}",0,"common",g,"timeline"
    else:
        for row,h,g,arm in jobs():
            yield f"r{row}-{h}-{g}-{arm}",row,h,g,arm


def launch(a):
    r, q = a.parent, a.study
    cert, panel, src = a.packs.parent/"out/certify/result.json", q/"panel/ids.npy", q/"src"
    if getattr(a,"streams",False):
        import json
        from harpq.lazy_experts import bound_bytes
        decision=json.loads(bound_bytes(q/"audit.json",a.streams,1<<20))
        if not decision["summary"]["4"]["passed"]:raise ValueError("primary 4 GiB gate failed")
        src=q/"stream-src"
    for tag,row,history,gib,arm in series(a):
        out = q/"out"/tag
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
    phase=p.add_mutually_exclusive_group()
    phase.add_argument("--transfer",action="store_true",help="paired packet-transfer experiment and separate event profiles")
    phase.add_argument("--streams",metavar="PRIMARY_SHA256",help="4 GiB same-stream ablation after primary gate")
    launch(p.parse_args())
