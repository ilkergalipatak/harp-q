"""Eight fresh user-observed requests under the same host ceiling; WSL cannot enforce total-client VRAM."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from audit_original_k_requests import PRIMARY
from audit_k_tail import GGUF
from harpq.integrity import sha256_file
from harpq.k_requests import PANEL,WIRE,KERNEL
from harpq.lazy_experts import bound_bytes


def design():
    for rep in (0,1):
        for i,(row,history) in enumerate(((0,"common"),(2,"own"))):
            for arm in (("packet","q4") if (rep+i)%2==0 else ("q4","packet")):
                yield f"w{rep}-r{row}-{history}-{arm}",row,history,arm


def launch(a):
    x,r=a.study,a.parent;src=x/"wire-src";panel=x/"panel/ids.npy"
    primary=json.loads(bound_bytes(x/"audit.json",a.sha,1<<20))
    if (primary["primary"]!=PRIMARY or not primary["summary"]["4"]["passed"] or
            [sha256_file(f) for f in (a.kernel,a.gguf,a.wire,panel)]!=[KERNEL,GGUF,WIRE,PANEL]):
        raise ValueError("unqualified model, packet path or control")
    cert=a.packs.parent/"out/certify/result.json"
    fixture=x/"wire-weights";seal=sha256_file(fixture/"seal.json")
    for tag,row,h,arm in design():
        d=x/"wire"/tag;d.mkdir(parents=True,mode=0o700)
        allowed=[Path(sys.prefix),r/"lib",src,panel,fixture/"seal.json",fixture/arm]
        if arm=="packet":
            allowed += [a.lib,a.kernel,cert]
            out=d/"packet";out.mkdir(mode=0o700)
            cmd=[sys.executable,"-u","scripts/run_k_request.py",r,fixture/arm,cert,panel,a.lib,out,a.kernel,
                 *a.hidden,"--gib","4","--row",str(row),"--arm","pair","--fresh-history",h,"--wire"]
        else:
            allowed += [a.wire,a.llama_lib]
            cmd=[a.wire,fixture/arm/"model.gguf","14","16","0","--wire-"+h]
        scope=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
               "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",r]
        for p in allowed:scope+=["--ro-bind",p,p]
        for p in (d,x/"tmp",Path.home()/".cache/harpq-gpu-locks"):scope+=["--bind",p,p]
        scope+=["--chdir",src,"--",sys.executable,"-u","scripts/measure_anchor_wire.py","--k-fixture",fixture,seal,panel,PANEL,str(row),
                "8",h,"4",d/"stream",*cmd]
        print("START",tag,flush=True)
        with (d/"log").open("x") as f:
            subprocess.run(scope,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=True,timeout=240)
        print("DONE",tag,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("parent","study","packs","lib","kernel","gguf","wire","llama_lib"):p.add_argument(n,type=Path)
    p.add_argument("sha");p.add_argument("hidden",nargs=3,type=Path);launch(p.parse_args())
