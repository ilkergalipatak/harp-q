"""Launch sequential, single-panel masked WSL clients from a fresh output namespace."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


def launch(a):
    python=Path(sys.executable)
    for arm in ("fit","wiki","play"):
        stem="page-" if a.pages else "out-"
        out=a.study/(stem+arm);out.mkdir(mode=0o700)
        panel=a.study/"panels"/(arm+".npy")
        fit=a.study/"out-fit";static=a.study/"page-fit/static.json"
        src=a.study/"src"
        cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
        ro=[Path(sys.prefix),a.parent/"lib",a.model,a.packs,a.crc,src,panel]
        args=[arm,a.model,a.packs,a.crc,panel,out]
        if a.pages:
            ro.append(fit);args.append(fit)
            if arm!="fit":
                ro.append(static);args.extend(("--static",static,"--static-sha",static_pin))
        elif arm!="fit":
            ro.append(fit);args.extend(("--layout",fit,"--layout-sha",layout_pin))
        for path in ro:cmd+=["--ro-bind",path,path]
        for path in (a.study/"tmp",out,Path.home()/".cache/harpq-gpu-locks"):
            cmd+=["--bind",path,path]
        script="qgroup_pages.py" if a.pages else "qgroup_study.py"
        cmd+=["--chdir",src,"--",python,"-u","scripts/"+script,*args]
        with (out/"log").open("x") as f:subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=f,
                                                         stderr=subprocess.STDOUT,check=True,timeout=900)
        if arm=="fit":
            if a.pages:static_pin=sha256(static.read_bytes()).hexdigest()
            else:layout_pin=sha256((fit/"layout.json").read_bytes()).hexdigest()
        print(arm,sha256((out/"result.json").read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("parent","study","model","packs","crc"):
        p.add_argument(k,type=Path)
    p.add_argument("--pages",action="store_true")
    launch(p.parse_args())
