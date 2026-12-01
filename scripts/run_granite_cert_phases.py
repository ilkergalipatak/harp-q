"""Two non-overlapping, single-request GPU 0 scopes on prebuilt phase binaries."""
import argparse,json
import os
from pathlib import Path
import subprocess
from audit_marian_bands import GPU,require
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle,gpu_lock,verify_cuda_mask

def run(root,ctx):
    src=Path(__file__).resolve().parents[1];d=ctx/"certified-phases-v1"
    require(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and not (d/"receipts.sha256").exists(),"fresh GPU 0 scope required")
    seals=[]
    with gpu_lock(GPU):
        for b in ("tight","wide"):
            idle=check_idle(GPU);verify_cuda_mask(GPU)
            adm=d/b/"admission.json"
            with adm.open("x") as f:json.dump(idle,f,sort_keys=True)
            exe=d/b/"build/native/cuda/harpq_granite_full"
            subprocess.run(["bash",src/"scripts/run_granite_layout.sh",root,src,ctx.parent,b,
                            "cert-phase32",sha256_file(exe),"paired","0",
                            "fc41d3d3dee04f12323908493e2d555ddc818fcec274fe6be1634c1847a86cbb"],check=True)
            for p in (exe,adm,d/b/"w0/period.json"):seals.append(f"{sha256_file(p)}  {p.relative_to(d)}")
            print(b,"finished",flush=True)
    with (d/"receipts.sha256").open("x") as f:
        for s in seals:print(s,file=f)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("context",type=Path)
    a=p.parse_args();run(a.root,a.context)
