"""Private-cold 4 GiB wire comparison, no new downloads or warm uncharged model."""
import argparse
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file
from harpq.k_requests import KERNEL, PANEL

ARMS = ("pair","host-fp32","host-q8")
SEAL = "7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57"


def design(correction=False):
    for rep in range(2):
        for row,h in ((0,"common"),(2,"own")):
            base=("pair","host-q8x2") if correction else ARMS
            arms=(base if row==0 else base[1:]+base[:1])
            for arm in (arms if rep==0 else reversed(arms)):
                yield f"h{rep}-r{row}-{h}-{arm}",row,h,arm


def launch(a):
    r,y,x=a.parent,a.study,a.previous
    fixture=x/"wire-weights"; panel=x/"panel/ids.npy"; cert=a.original.parent/"out/certify/result.json"
    if [sha256_file(p) for p in (a.host,a.kernel,panel,fixture/"seal.json")]!=[a.sha,KERNEL,PANEL,SEAL]:
        raise ValueError("unsealed input")
    for tag,row,h,arm in design(a.correction):
        d=y/"out"/tag; out=d/"packet"; out.mkdir(parents=True,mode=0o700)
        cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",r]
        allowed=[Path(sys.prefix),r/"lib",y/"src",a.kernel,a.lib,cert,panel,fixture/"seal.json",fixture/"packet"]
        if arm!="pair":allowed.extend([a.host,a.llama_lib])
        for p in allowed:cmd+=["--ro-bind",p,p]
        for p in (d,y/"tmp",Path.home()/".cache/harpq-gpu-locks"):cmd+=["--bind",p,p]
        cmd+=["--chdir",y/"src","--",sys.executable,"-u","scripts/measure_anchor_wire.py","--k-fixture",
              fixture,SEAL,panel,PANEL,str(row),"8",h,"4",d/"stream",sys.executable,"-u","scripts/run_k_request.py",
              r,fixture/"packet",cert,panel,a.lib,out,a.kernel,*a.hidden,"--gib","4","--arm",arm,
              "--row",str(row),"--fresh-history",h,"--wire"]
        if arm!="pair":cmd+=["--host-lib",a.host,"--host-sha",a.sha]
        print("START",tag,flush=True)
        with (d/"log").open("x") as log:
            subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        print("DONE",tag,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("parent","study","previous","original","lib","kernel","host","llama_lib"):p.add_argument(n,type=Path)
    p.add_argument("sha");p.add_argument("hidden",nargs=3,type=Path)
    p.add_argument("--correction",action="store_true");launch(p.parse_args())
