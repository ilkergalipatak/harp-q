"""One offline 4-GiB, no-swap job; fit and development panels never share a mount."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file
from harpq.qswap import PINS
from harpq.qconfirm import chunk_pin


def launch(a):
    chunk=getattr(a,"chunk",None)
    if chunk is not None and a.job not in ("external","micro"):raise ValueError("no training on confirmation IDs")
    out=a.study/(a.job if chunk is None else f"{a.job}-{chunk}");out.mkdir(mode=0o700);tmp=out/"tmp";tmp.mkdir(mode=0o700)
    src=a.study/"src";maps=a.lang/"fit/maps.npz";fit=a.study/"probe/result.json"
    if chunk is not None:
        seal=a.study/"panels/seal.json";pin=chunk_pin(seal,chunk)
        panel=seal.parent/f"chunk-{chunk}.npy";fitpin="none";extra=[]
    elif a.job=="probe":
        panel=a.swap/"panels/fit.npy";pin=PINS["fit"];fitpin="none";extra=[]
    elif a.job in ("micro","external"):
        if len(a.panel_pin)!=64:raise ValueError("explicit confirmation-panel pin required")
        panel=a.study/"micro-panels/dev.npy";pin=a.panel_pin;fitpin="none";extra=[]
    else:
        if len(a.fit_pin)!=64 or len(a.panel_pin)!=64:raise ValueError("explicit input pins required")
        panel=a.study/"panels/dev.npy";pin=a.panel_pin;fitpin=a.fit_pin;extra=[fit]
    cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
         "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
    paths=[src,Path(sys.prefix),a.parent/"lib",panel]
    if a.job=="external":
        exe=a.external/"score-control";gguf=a.external/"gguf-exact/mistral-q4_k_m.gguf"
        paths+=[exe,gguf,a.external/"llama-build/bin"]
        if chunk is not None:paths.append(seal)
    else:paths+=[a.model,a.packs,a.crc,maps,*extra]
    for path in paths:
        cmd+=["--ro-bind",path,path]
    for path in (out,Path.home()/".cache/harpq-gpu-locks"):cmd+=["--bind",path,path]
    worker=(["scripts/qlayer_external.py",panel,exe,gguf,out] if a.job=="external" else
            ["scripts/qlayer_model.py",a.job,panel,a.model,a.packs,a.crc,maps,fit,pin,fitpin,out])
    if chunk is not None and a.job=="external":worker+=["--seal",seal,"--chunk",str(chunk)]
    cmd+=["--chdir",src,"--",sys.executable,"-u",*worker]
    with (out/"log").open("x") as f:
        ret=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                           env=dict(os.environ,TMPDIR=str(tmp)),timeout=3600)
    if ret.returncode:raise RuntimeError((out/"log").read_text()[-2000:])
    print(out.name,sha256_file(out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("job",choices=("probe","screen","micro","external"))
    for k in ("parent","study","swap","lang","model","packs","crc"):p.add_argument(k,type=Path)
    p.add_argument("--fit-pin",default="");p.add_argument("--panel-pin",default="");p.add_argument("--external",type=Path)
    p.add_argument("--chunk",type=int,choices=range(8))
    launch(p.parse_args())
