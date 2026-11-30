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


def head_design():
    base=(("pair",False),("host-q8x2",False),("host-q8x2",True))
    for rep in (0,1):
        for g in ((4,2) if rep==0 else (2,4)):
            for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
                n=(g//2+i)%3
                arms=base[n:]+base[:n]
                for arm,head in (arms if rep==0 else reversed(arms)):
                    yield f"d{rep}-g{g}-r{row}-{h}-{arm}"+("-head" if head else ""),row,h,arm,g,head


def stall_design():
    for rep in (0,1):
        for g in ((2,4) if not rep else (4,2)):
            for row,h in (((1,"own"),(3,"common")) if not rep else ((3,"common"),(1,"own"))):
                yield f"s{rep}-g{g}-r{row}-{h}",row,h,"host-q8x2",g,True


def window_design():
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            for window in ((False,True) if i==rep else (True,False)):
                yield f"w{rep}-g2-r{row}-{h}-"+("window" if window else "base"),row,h,"host-q8x2",2,True


def qkv_design():
    modes=("base","separate","group")
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            arms=modes[i:]+modes[:i]
            for mode in (arms if not rep else reversed(arms)):
                yield f"q{rep}-g4-r{row}-{h}-{mode}",row,h,"host-q8x2",4,True


def rows_design(placement=False):
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            candidate="layout" if placement else "rows"
            for mode in (("base",candidate) if i==rep else (candidate,"base")):
                yield f"n{rep}-g4-r{row}-{h}-{mode}",row,h,"host-q8x2",4,True


def launch(a):
    r,y,x=a.parent,a.study,a.previous
    fixture=x/"wire-weights"; panel=x/"panel/ids.npy"; cert=a.original.parent/"out/certify/result.json"
    if [sha256_file(p) for p in (a.host,a.kernel,panel,fixture/"seal.json")]!=[a.sha,KERNEL,PANEL,SEAL]:
        raise ValueError("unsealed input")
    trials=head_design() if a.heads else ((*trial,4,False) for trial in design(a.correction))
    if a.stalls:trials=stall_design()
    if a.windows:trials=window_design()
    if a.qkv:trials=qkv_design()
    if a.rows:trials=rows_design()
    if a.placement:trials=rows_design(True)
    for tag,row,h,arm,g,head in trials:
        d=y/"out"/tag; out=d/"packet"; out.mkdir(parents=True,mode=0o700)
        cmd=["systemd-run","--user","--quiet","--scope","-p",f"MemoryMax={g}G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",r]
        allowed=[Path(sys.prefix),r/"lib",y/"src",a.kernel,a.lib,cert,panel,fixture/"seal.json",fixture/"packet"]
        if arm!="pair":allowed.extend([a.host,a.llama_lib])
        for p in allowed:cmd+=["--ro-bind",p,p]
        for p in (d,y/"tmp",Path.home()/".cache/harpq-gpu-locks"):cmd+=["--bind",p,p]
        cmd+=["--chdir",y/"src","--",sys.executable,"-u","scripts/measure_anchor_wire.py"]
        if a.qkv or a.rows or a.placement:cmd.append("--client-io")
        cmd+=["--k-fixture",
              fixture,SEAL,panel,PANEL,str(row),"8",h,str(g),d/"stream",sys.executable,"-u","scripts/run_k_request.py",
              r,fixture/"packet",cert,panel,a.lib,out,a.kernel,*a.hidden,"--gib",str(g),"--arm",arm,
              "--row",str(row),"--fresh-history",h,"--wire"]
        if arm!="pair":cmd+=["--host-lib",a.host,"--host-sha",a.sha]
        if head:cmd.append("--fused-head")
        if a.stalls:cmd.append("--stall-trace")
        if a.windows and tag.endswith("-window"):cmd.append("--window")
        if a.qkv and not tag.endswith("-base"):cmd+=["--qkv",tag.rsplit("-",1)[1]]
        if a.rows and tag.endswith("-rows"):cmd.append("--native-rows")
        if a.placement and tag.endswith("-layout"):cmd.append("--attention-layout")
        print("START",tag,flush=True)
        with (d/"log").open("x") as log:
            subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        print("DONE",tag,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("parent","study","previous","original","lib","kernel","host","llama_lib"):p.add_argument(n,type=Path)
    p.add_argument("sha");p.add_argument("hidden",nargs=3,type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--correction",action="store_true")
    group.add_argument("--heads",action="store_true")
    group.add_argument("--stalls",action="store_true")
    group.add_argument("--windows",action="store_true")
    group.add_argument("--qkv",action="store_true")
    group.add_argument("--rows",action="store_true")
    group.add_argument("--placement",action="store_true");launch(p.parse_args())
