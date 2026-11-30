"""Run in fresh hard host limits, with no visibility of other weight representations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes


def jobs(mode,base=None):
    if mode=="profile":
        for g in (2,4):yield f"profile-{g}",g,0,"profile"
        return
    if mode=="overlap":
        if base not in ("chunks","serial"):raise ValueError("unknown baseline verifier")
        for rep in (0,1):
            for row in (0,1):
                for arm in ((base,"ahead") if (rep+row)%2==0 else ("ahead",base)):
                    yield f"look-r{rep}-g2-p{row}-{arm}",2,row,arm
        yield "look-negative-4",4,0,"ahead"
        return
    for rep in (0,1):
        for g in ((2,4) if rep==0 else (4,2)):
            for row in (0,1):
                for arm in (("serial","chunks") if (row+rep+g//2)%2 else ("chunks","serial")):
                    yield f"r{rep}-g{g}-p{row}-{arm}",g,row,arm


def long_choice(first,second):
    if (not first['host_strict'] or not first['warm_io_exact'] or
            not (first['passed'] or second['passed'])):raise ValueError('no accepted improvement')
    base='chunks' if first['passed'] else 'serial'
    if second['control']!=base or first['kernel']!=second['kernel']:raise ValueError('different verifier')
    return base,('ahead' if second['passed'] else base)


def launch(a):
    w,r,k=a.study,a.parent,a.packs
    if a.mode=="pairs":
        if not a.profile_sha:raise ValueError("requires sealed phase result")
        gate=json.loads(bound_bytes(w/"profile.json",a.profile_sha,1<<20))
        if not gate["try_chunks"] or gate["kernel"]!=sha256_file(a.kernel):raise ValueError("phase gate failed")
    base=None;series=None
    if a.mode in ("overlap","long"):
        if not a.pairs_sha:raise ValueError("requires sealed verifier result")
        gate=json.loads(bound_bytes(w/"pairs.json",a.pairs_sha,1<<20))
        if (not gate["host_strict"] or not gate["warm_io_exact"] or len(gate["cases"])!=16 or
                gate["kernel"]!=sha256_file(a.kernel)):raise ValueError("failed prior host or packet proof")
        base="chunks" if gate["passed"] else "serial"
        if a.mode=="long":
            if not a.overlap_sha:raise ValueError("requires overlap audit")
            second=json.loads(bound_bytes(w/"overlap.json",a.overlap_sha,1<<20))
            if second["primary"]!=a.pairs_sha:raise ValueError("different primary")
            base,winner=long_choice(gate,second)
            series=[(f"long-{g}",g,0,winner) for g in (2,4)]
    src=w/{"overlap":"overlap-src","long":"long-src"}.get(a.mode,"src");cert=k.parent/"out/certify/result.json"
    for tag,g,row,arm in (series if series else jobs(a.mode,base)):
        out=w/"out"/tag;out.mkdir(mode=0o700)
        cmd=["systemd-run","--user","--quiet","--scope","-p",f"MemoryMax={g}G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",r]
        for path in (Path(sys.prefix),r/"lib",a.lib,a.kernel,src,k,cert,a.cal):
            cmd+=["--ro-bind",path,path]
        for path in (w/"tmp",out,Path.home()/".cache/harpq-gpu-locks"):cmd+=["--bind",path,path]
        cmd+=["--chdir",src,"--",sys.executable,"-u","scripts/run_k_verify.py",r,k,cert,a.cal,a.lib,out,
              *a.hidden,"--gib",str(g),"--row",str(row),"--kernel",a.kernel,"--arm",arm]
        if arm=="ahead" and base=="chunks":cmd.append("--chunk-base")
        if a.mode=="long":cmd.append("--long")
        print("START",tag,flush=True)
        with (out/"log").open("x") as log:
            subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240)
        print("DONE",tag,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("profile","pairs","overlap","long"))
    for n in ("parent","study","packs","cal","lib","kernel"):p.add_argument(n,type=Path)
    p.add_argument("hidden",nargs=3,type=Path);p.add_argument("--profile-sha");p.add_argument("--pairs-sha")
    p.add_argument("--overlap-sha");launch(p.parse_args())
