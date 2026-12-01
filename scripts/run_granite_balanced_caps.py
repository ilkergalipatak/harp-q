"""Fresh chronological cross-cap clocks; each worker is isolated by the original launcher."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from audit_granite_ahead import audit
from audit_marian_bands import read, require
from harpq.granite_balanced_caps import jobs
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask
from run_granite_ahead import EXE, GPU

OLD = ("selected-read-ahead-v1", "selected-read-ahead-repeat-v1")
PINS = ("cea254b6083ad9ca00d49998fcbc98f515491a13421284ee466ad311badda863",
        "80b539b025e4d2f952f1229b0c78316d4a267541752e7aca997155b3fe046c0b")


def admitted(ctx):
    out = []
    for w, (name, pin) in enumerate(zip(OLD, PINS)):
        old = ctx / name
        f = read(old / "final.json", pin)
        require(f["passes"] and f==audit(ctx,old,f["ledger"],f["qualification"],pilot_pin=PINS[0] if w else None),
                "original numerical or performance gate")
        out.append(f)
    return out


def run(root, ctx):
    d=ctx/"balanced-caps-v1"; src=Path(__file__).resolve().parents[1]
    require(os.environ.get("CUDA_VISIBLE_DEVICES")==GPU,"GPU 0 UUID required")
    admitted(ctx)
    seals=[]
    with gpu_lock(GPU):
        for i,(wave,b,arm) in enumerate(jobs()):
            require(sha256_file(d/b/"build/native/cuda/harpq_granite_full")==EXE[b],"changed executable")
            idle=check_idle(GPU); verify_cuda_mask(GPU)
            tag=f"p{i}-{arm}"; admission=d/b/(tag+"-idle.json")
            with admission.open("x") as f:
                json.dump(dict(gpu=idle,boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()),f,sort_keys=True)
            subprocess.run(["bash",src/"scripts/run_granite_layout.sh",root,src,ctx.parent,b,"balanced-caps32",
                            EXE[b],arm,str(wave),f"p{i}"],check=True)
            for path in (admission,d/b/tag/"period.json"):
                seals.append(f"{sha256_file(path)}  {path.relative_to(d)}")
            print(i,wave,b,arm,flush=True)
    with (d/"clock.sha256").open("x") as f:print(*seals,sep="\n",file=f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("context",type=Path)
    a=p.parse_args();run(a.root,a.context)
