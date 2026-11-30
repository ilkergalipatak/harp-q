"""Observe one unchanged HARP-Q worker admission. Supervisor imports no ML runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
from budget_scope import cgroup_mib,cold_private,save


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def child(a):
    def mark(name):print("HARP_STAGE "+name,flush=True)
    cgroup_mib(a.host);mark("starting_torch_import")
    import torch
    mark("torch_imported")
    from granite_rtn_cap_run import enforce
    from granite_rtn_cache_run import run
    mark("model_runtime_imported")
    receipt=enforce(320<<20)
    save(a.out/"device.json",receipt);mark("cap_witnessed")
    a.cell="frequency4";a.period=-1
    try:
        run(a,host_mib=a.host)
    except torch.OutOfMemoryError as exc:
        if "CUDA" not in str(exc):raise
        result=dict(outcome="torch_cuda_oom",error=str(exc),peak=torch.cuda.max_memory_reserved())
    else:result=dict(outcome="completed",result=digest(a.out/"result.json"))
    save(a.out/"child.json",result)


def observe(a):
    cg=cgroup_mib(a.host);model=a.core/"shared.pt"
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8":raise ValueError("GPU identity")
    if digest(a.manifest)!="6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f":raise ValueError("manifest")
    manifest=json.loads(a.manifest.read_text());shared=digest(model)
    if shared!=manifest["shared"]:raise ValueError("private core mismatch")
    files=sorted(a.core.iterdir());pages=cold_private(a.core,files)
    def snap():
        events={k:int(v) for k,v in (s.split() for s in (cg/"memory.events").read_text().splitlines())}
        return dict(events=events,peak=int((cg/"memory.peak").read_text()),current=int((cg/"memory.current").read_text()))
    before=snap();base=dict(host=a.host,cap=320,group=cg.name,shared=shared,inode=model.stat().st_ino,
                           files=len(files),pages=pages,resident=0,before=before)
    save(a.out/"cold.json",base)
    with (a.out/"child.log").open("xb") as f:
        rc=subprocess.run([sys.executable,__file__,"child",*sys.argv[2:]],stdout=f,stderr=f,timeout=300).returncode
    after=snap()
    from harpq.granite_pressure import admission_outcome
    f=a.out/"child.json";worker=json.loads(f.read_text()) if f.exists() else None
    outcome=admission_outcome(rc,after["events"]["oom_kill"]-before["events"]["oom_kill"],worker and worker["outcome"])
    markers=[l.split()[1] for l in (a.out/"child.log").read_text().splitlines() if l.startswith("HARP_STAGE ")]
    if not markers:raise ValueError("no worker milestones")
    save(a.out/"admission.json",dict(outcome=outcome,rc=rc,after=after,cold=digest(a.out/"cold.json"),
                                     log=digest(a.out/"child.log"),markers=markers,worker=worker))
    print(digest(a.out/"admission.json"),outcome,markers[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("observe","child"))
    p.add_argument("host",type=int,choices=(384,6144))
    for key in ("core","manifest","pack","lib","ranks","out"):p.add_argument(key,type=Path)
    a=p.parse_args();(observe if a.mode=="observe" else child)(a)
