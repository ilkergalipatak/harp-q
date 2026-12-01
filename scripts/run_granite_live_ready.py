"""Two prompt-only Granite requests, fresh zero-swap scope per arm. No downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PANEL = "1e7590c772916eefb9e53e1de551ba29d9053e756e9d4f5eef864c32efcffdec"
CERT = "c9ca197ff0466c68a4aaf4d40142b8867a1418017041a9e3b2b89700c9fc76d3"
GPU = "GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
MAPS = {
    "tight": (224,"tight16-v1/maps/frequency1.slots","ae055fc4048fd18cc976202714085129ccff9871302684f428e05635b02a4c16"),
    "wide": (384,"small-cache-v1/maps/frequency2.slots","a9d97b6d478887148fd49f6c279df4dd9cd2b216b4c4e972680b0f427a39e7ae"),
}

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def save(path,obj):
    with path.open("x") as f:json.dump(obj,f,sort_keys=True)

def paths(a):
    gn=a.study.parent.parent
    return (a.study/a.budget/"build/native/cuda/harpq_granite_full",gn/"capture/inventory.txt",
            gn/"context32-v1/paired-native-v1/bundle",gn/"full-v1/shared",
            gn/MAPS[a.budget][1],gn/"context32-v1/frame-cert-v1/frames.hqgf1")

def execute(a):
    if ((a.staggered and (a.lockstep or a.pair_index or a.arm not in ("serial","staggered")))
            or (not a.staggered and a.arm=="staggered")):
        raise ValueError("invalid event-triggered cohort")
    if a.lockstep and (a.pair_index or a.arm=="serial") or (not a.lockstep and a.arm=="separate"):
        raise ValueError("invalid lockstep control")
    exe,inv,pack,shared,slots,cert=paths(a)
    cap,_,pin=MAPS[a.budget];tag=a.arm if a.period is None else "p"+str(a.period)+"-"+a.arm
    if a.pair_index:tag=f"h{a.pair_index}-"+tag
    out=a.study/a.budget/tag
    if digest(exe)!=a.exe or digest(slots)!=pin or digest(cert)!=CERT or os.environ["CUDA_VISIBLE_DEVICES"]!=GPU:
        raise ValueError("changed worker, placement, certificate or device")
    if a.child:
        cg=Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().strip().split("0::")[-1].lstrip("/")
        if (not cg.name.startswith("run-") or int((cg/"memory.max").read_text())!=cap<<20 or
                int((cg/"memory.swap.max").read_text()) or (a.study.parent/"cert-clock-v1").exists()):
            raise ValueError("unqualified scope")
        start=time.monotonic_ns()
        with (out/"native.log").open("xb") as f:
            rc=subprocess.run([exe,inv,pack,shared,out,"--ready-full" if a.period is None else "--ready-clock",a.arm,slots,pin,cert],
                              stdout=f,stderr=f,timeout=420).returncode
        interval={"interval":[start,time.monotonic_ns()]} if a.pair_index or a.lockstep or a.staggered else {}
        save(out/"scope.json",dict(**interval,group=cg.name,cap=cap<<20,swap=0,peak=int((cg/"memory.peak").read_text()),
             events=(cg/"memory.events").read_text(),rc=rc,exe=a.exe,map=pin,cert=CERT,
             files={p.name:digest(p) for p in out.iterdir() if p.is_file()}))
        if rc:raise SystemExit(rc)
        return
    from harpq.mixtral_wsl import gpu_lock,check_idle,verify_cuda_mask
    panel=a.study.parent/"cert-clock-v1/panel.json"
    if digest(panel)!=PANEL:raise ValueError("wrong frozen prompts")
    panel_prompts=json.loads(panel.read_bytes())["prompts"]
    if a.pair_index:
        from harpq.granite_seven import EXE,pair_view
        if a.exe!=EXE[a.budget] or (a.period is None and a.arm!="paired"):raise ValueError("not enrolled")
        prompts,_,_=pair_view(panel_prompts,a.pair_index)
    else:prompts=panel_prompts[:2]
    if a.period is not None:
        from harpq.granite_live_ready import clock_job
        from audit_granite_live_ready import audit
        arm,reverse=clock_job(a.budget,a.period,lockstep=a.lockstep,staggered=a.staggered)
        if a.pair_index:
            from audit_granite_seven import admitted
            admitted(a.study,a.qual)
        else:
            if a.staggered:
                from audit_granite_staggered import qualify as verify
            else:verify=lambda s,p:audit(s,p,lockstep=a.lockstep)
            qual=read_qualified(a.study,a.qual,verify)
            if qual["workers"][a.budget+"/"+arm]["exe"]!=a.exe:raise ValueError("wrong clock binary")
        if arm!=a.arm:raise ValueError("wrong clock arm")
        if reverse:prompts.reverse()
    data="".join(" ".join(map(str,row))+"\n" for row in prompts).encode()
    with gpu_lock(GPU):
        idle=check_idle(GPU);verify_cuda_mask(GPU);out.mkdir()
        save(out.parent/(tag+"-admission.json"),dict(idle=idle,prompt_sha=hashlib.sha256(data).hexdigest()))
        script=Path(__file__).resolve()
        binds=[arg for path in (a.root/"lib",script,exe,inv,pack,shared,slots,cert)
               for arg in ("--ro-bind",path,path)]
        subprocess.run(["systemd-run","--user","--quiet","--scope","-p",f"MemoryMax={cap}M","-p","MemorySwapMax=0",
              "--","bwrap","--unshare-net","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc",
              "--tmpfs",a.root,*binds,"--bind",out,out,"--chdir",out,"--tmpfs","/tmp",
              "--setenv","TMPDIR","/tmp","--setenv","PYTHONPATH","","/usr/bin/python3",script,*sys.argv[1:],"--child"],
              input=data,check=True)

def read_qualified(study,pin,audit):
    if not pin or digest(study/"qualification.json")!=pin:raise ValueError("unsealed qualification")
    row=json.loads((study/"qualification.json").read_bytes())
    if row!=audit(study,row["ledger"]):raise ValueError("qualification replay failed")
    return row

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","study"):p.add_argument(name,type=Path)
    p.add_argument("budget",choices=MAPS);p.add_argument("arm",choices=("serial","paired","separate","staggered"))
    p.add_argument("exe");p.add_argument("--child",action="store_true")
    p.add_argument("--pair-index",type=int,choices=range(1,8))
    p.add_argument("--lockstep",action="store_true")
    p.add_argument("--staggered",action="store_true")
    p.add_argument("--period",type=int,choices=range(4));p.add_argument("--qual");execute(p.parse_args())
