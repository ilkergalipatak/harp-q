"""Run one pre-registered ABBA period, or qualify both allocation controls."""
import argparse,os,subprocess
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from budget_scope import cgroup
from granite_external_run import INPUTS,GGUF,LIBS
from harpq.granite_gguf import budget_record
from harpq.integrity import sha256_file
from prepare_marian_bands import save

EXE="0b8bacb782c2efd31f5e1ec5c7e4bb6c0e3f72a9d50f1960a422e10b55228a43"
FIXED="5ed408ffe08f662c9e77b589d976c14f359882fd11cd6c3b4ae5f510f71ae351"
PARITY="74edbd02e11d7f1cbd9b2ae25f76b651e91f0ef8aaf5592366c5644cb731f0ec"
PERIODS=("external","harp","harp","external")


def qualify(root):
    require(read(root/"parity.json",PARITY)["pass_all"] and sha256_file(root/"cap-control")==EXE,"parity or controller")
    proof={}
    for n in (4,25):
        d=root/f"probe{n}";log=(d/"run.log").read_text()
        rc=int((d/"exit.txt").read_text())
        proof[str(n)]=budget_record(log,n==4)
        if n==4:require(rc==0 and sha256_file(d/"fixed.bin")==FIXED and "offloaded 4/25 layers to GPU" in log,"positive control")
        else:require(rc==3 and (d/"fixed.bin").stat().st_size==0 and "failed to allocate CUDA0 buffer" in log,"negative control")
    save(root/"admission.json",dict(probe=proof,exe=EXE,gguf=GGUF,parity=PARITY));print(sha256_file(root/"admission.json"))


def run(a):
    cg=cgroup(6);require(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and
                          read(a.admission,a.pin)["parity"]==PARITY,"worker admission")
    arm=PERIODS[a.phase];r=dict(arm=arm,phase=a.phase,gpu=GPU,inputs=INPUTS,admission=a.pin)
    if arm=="external":
        require(sha256_file(a.exe)==EXE and sha256_file(a.gguf)==GGUF and
                all(sha256_file(a.libs/k)==v for k,v in LIBS.items()),"unsealed external runtime")
        raw=a.out/"fixed.bin";log=a.out/"clock.log"
        with raw.open("xb") as o,log.open("xb") as e:
            subprocess.run([str(a.exe),str(a.gguf),"4","clock"],input=" ".join(map(str,np.ravel(INPUTS))).encode(),
                           stdout=o,stderr=e,check=True,timeout=180)
        lines=log.read_text();require("offloaded 4/25 layers to GPU" in lines and sha256_file(raw)==FIXED,"timed external scores")
        ns=np.zeros((4,2,7),dtype="i8")
        for line in lines.splitlines():
            if line.startswith("GXCLOCK "):
                rep,q,j,t=map(int,line.split()[1:])
                require(0<=rep<4 and q in (0,1) and 0<=j<7 and t>0 and ns[rep,q,j]==0,"bad clock")
                ns[rep,q,j]=t
        require(ns.min()>0,"incomplete clock")
        r.update(ns=ns.tolist(),budget=budget_record(lines,True),fixed=FIXED,log=sha256_file(log),exe=EXE)
    else:
        from granite_rtn_cap_run import enforce
        from granite_rtn_cache_run import run as run_slots
        from granite_selected_cal import start
        start(a.core,True);r["probe"]=enforce();a.cell="frequency4";a.period=2 if a.phase==1 else 3
        run_slots(a)
        r["harp"]=sha256_file(a.out/"result.json")
    r["host_peak"]=int((cg/"memory.peak").read_text());r["host_cap"]=int((cg/"memory.max").read_text())
    save(a.out/"period.json",r);print(sha256_file(a.out/"period.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("qualify");q.add_argument("root",type=Path)
    q=sub.add_parser("period");q.add_argument("phase",type=int,choices=range(4))
    for k in ("admission","out"):q.add_argument(k,type=Path)
    q.add_argument("pin")
    for k in ("exe","gguf","libs","core","lib","manifest","pack","ranks"):q.add_argument("--"+k,type=Path)
    a=p.parse_args();qualify(a.root) if a.mode=="qualify" else run(a)
