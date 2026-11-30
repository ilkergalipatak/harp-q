"""Replay the pinned 4 GiB attested client in fresh scopes, with/without first-forward clocks."""
import argparse
from pathlib import Path
import subprocess
import sys

from audit_k_tail import bounded, need, sha256_file
from harpq.k_requests import PANEL, KERNEL
from launch_k_host import SEAL
from launch_k_wire import ATTEST_PRIMARY, attest_budgets
from screen_k_attest import CRC, TABLE

WIRE_PARENT="af6eb6a1fff38f43d4747bc045bb0bad4359db96f2e265d4e827440faadf6bd3"
PROMPT="68b6d30dda04bdeadd91bf15b0b29297ccf36e5afdb8d45a8ffc84d05f35397b"


def design(body=False):
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            modes=("plain","body" if body else "trace")
            for mode in (modes if (rep+i)%2==0 else reversed(modes)):
                yield f"{'b' if body else 'e'}{rep}-g4-r{row}-{h}-{mode}",f"w{rep}-g4-r{row}-{h}-packet",row,h,mode


def command(previous,out,mode):
    need(previous[-5:-2]==["--native-auth","parallel","--attestation"] and previous[-1]==TABLE,
         "not the frozen attested client")
    cmd=previous.copy()
    cmd[8]=str(out)
    return cmd+{"plain":[],"trace":["--prompt-events"],"body":["--body-upload"],
                "capture":["--capture-block2"]}[mode]


def span_design():
    return [("t"+tag[1:].replace("-trace","-span"),ref,row,h,"span" if mode=="trace" else mode)
            for tag,ref,row,h,mode in design()]


def qualify_body(path):
    p=bounded(path/"audit.json",PROMPT)
    need(p["parent"]==ATTEST_PRIMARY and p["external"]==WIRE_PARENT and p["decision"]["representative"]
         and p["host_ms"]["host"]>=.10*p["ttft_ms"][0],"no measured second-copy budget")


def launch(a):
    p,y=a.previous,a.study
    primary=bounded(p/"audit.json",ATTEST_PRIMARY);wire=bounded(p/"wire-audit.json",WIRE_PARENT)
    need(attest_budgets(primary,primary["expand_kernel"])=={4} and wire["primary"]==ATTEST_PRIMARY,
         "ineligible prefill path")
    if a.body:qualify_body(a.body)
    trials=design(bool(a.body))
    if getattr(a,"warm_span",None):
        from k_warm_capture import ADAPTER
        need(sha256_file(a.warm_span)==ADAPTER,"different native activity tracer")
        trials=span_design()
    if getattr(a,"capture_block2",False):
        trials=[(f"capture-r{row}-{h}",f"w0-g4-r{row}-{h}-packet",row,h,"capture")
                for row,h in ((1,"own"),(3,"common"))]
    if a.layer_budget:
        from k_layer_budget import design as layer_design, plan
        from harpq.k_requests import WIRE
        from audit_k_tail import GGUF
        key="a0-g4-r1-own-attested"
        layout=plan(a.layer_budget,bounded(p/"out"/key/"packet/run.json",primary["cases"][key]["run"]))
        need(layout["near"]==10,"unexpected nearest count")
        trials=layer_design()
        q4ref="w0-g4-r1-own-q4"
        base=bounded(p/"wire"/q4ref/"stream/raw.json",wire["records"][q4ref]["raw"])["command"]
        need([sha256_file(Path(v)) for v in base[:2]]==[WIRE,GGUF],"different external client/model")
    for tag,ref,row,h,mode in trials:
        old=bounded(p/"wire"/ref/"stream/raw.json",wire["records"][ref]["raw"])["command"]
        d=y/"out"/tag;out=d/"packet"
        cmd=command(old,out,"plain" if mode in ("primary","near","span") else mode)
        r,packet,cert,panel,lib=map(Path,cmd[3:8]);fixture=packet.parent
        kernel=Path(cmd[9]);host=Path(cmd[cmd.index("--host-lib")+1])
        expand=Path(cmd[cmd.index("--expand-lib")+1]);table=Path(old[-2])
        need(Path(cmd[0])==Path(sys.executable) and p.parent==r==y.parent and table==p/"fixture.hqat" and
             [sha256_file(f) for f in (fixture/"seal.json",panel,kernel,lib,host,expand,table)]==
             [SEAL,PANEL,KERNEL,CRC,cmd[cmd.index("--host-sha")+1],primary["expand_kernel"],TABLE],
             "different inputs, kernel or layout")
        allowed=[packet,lib,kernel,cert,host,expand,table]
        if mode=="span":
            cmd+=["--warm-span",str(a.warm_span)]
            allowed.append(a.warm_span)
        if mode in ("primary","near"):
            q4ref=ref.removesuffix("packet")+"q4"
            cmd=bounded(p/"wire"/q4ref/"stream/raw.json",wire["records"][q4ref]["raw"])["command"].copy()
            need(cmd[:2]==base[:2] and cmd[2:]==["14","16","0","--wire-"+h],"wrong primary control")
            if mode=="near":cmd[2]=str(layout["near"])
            allowed=[fixture/"q4",Path(cmd[0])]
            d.mkdir(parents=True,mode=0o700)
        else:out.mkdir(parents=True,mode=0o700)
        scope=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
               "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",r]
        for path in (Path(sys.prefix),r/"lib",y/"src",panel,fixture/"seal.json",a.llama_lib,*allowed):
            scope+=["--ro-bind",path,path]
        for path in (d,y/"tmp",Path.home()/".cache/harpq-gpu-locks"):scope+=["--bind",path,path]
        scope+=["--chdir",y/"src","--",sys.executable,"-u","scripts/measure_anchor_wire.py","--client-io",
                "--spin","default","--k-fixture",fixture,SEAL,panel,PANEL,str(row),"8",h,"4",d/"stream",*cmd]
        print("START",tag,flush=True)
        with (d/"log").open("x") as log:
            subprocess.run(scope,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=240,check=True)
        print("DONE",tag,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("study","previous","llama_lib"):p.add_argument(n,type=Path)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--body",type=Path,metavar="SEALED_PROFILE_STUDY")
    g.add_argument("--layer-budget",type=Path,metavar="SEALED_MANIFEST")
    g.add_argument("--capture-block2",action="store_true")
    g.add_argument("--warm-span",type=Path)
    launch(p.parse_args())
