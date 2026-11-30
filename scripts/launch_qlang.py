"""Serial, offline, single-GPU scopes. Fit may see only the calibration IDs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file


def launch(a):
    src=a.study/"src";pan=a.study/"panels";locks=Path.home()/".cache/harpq-gpu-locks"
    job=a.job;out=a.study/job;out.mkdir(mode=0o700);tmp=out/"tmp";tmp.mkdir(mode=0o700)
    paths=[src,Path(sys.prefix),a.parent/"lib"]
    old=a.parent/"input-recovery.Jcxe4w"/"ids.npy"
    if job=="external":
        args=[a.external/"score-control",a.external/"gguf-exact/mistral-q4_k_m.gguf",
              a.external/"external/replay.json",old,pan/"wiki.npy",pan/"play.npy"]
        paths+=[*args,a.external/"llama-build/bin"];script="qlang_external"
    elif job=="screen20":
        if a.swap is None or a.training_from is None:raise ValueError("sealed training and map roots required")
        panel=a.training_from/"panels/fit.npy";fit=a.training_from/"probe/result.json";maps=a.swap/"fit/maps.npz"
        paths+=[a.model,a.anchor/"packs",a.crc,panel,maps,fit]
        script="qswap_model";args=[job,panel,a.model,a.anchor/"packs",a.crc,maps,fit,fit]
    elif a.swap is not None:
        prior=a.swap;panel=(prior/"panels/wiki.npy" if job=="replay" else pan/(("fit" if job=="probe" else job)+".npy"))
        maps=prior/"fit/maps.npz";fit=a.study/"probe/result.json";ref=prior/"wiki/result.json"
        paths+=[a.model,a.anchor/"packs",a.crc,panel,maps]
        if job in ("wiki","play"):paths.append(fit)
        if job=="replay":paths.append(ref)
        script="qswap_model";args=[job,panel,a.model,a.anchor/"packs",a.crc,maps,fit,ref]
    else:
        panel=old if job=="replay" else pan/(job.removeprefix("diag-")+".npy")
        ref=a.anchor/"run1/4.json";fit=a.study/"fit"
        paths+=[a.model,a.anchor/"packs",a.crc,panel]
        if job=="replay":paths.append(ref)
        if job in ("wiki","play"):paths.extend((fit/"maps.npz",fit/"result.json"))
        script="qlang_model";args=[job,panel,a.model,a.anchor/"packs",a.crc,ref,fit]
    cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
         "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
    for path in paths:cmd.extend(("--ro-bind",path,path))
    for path in (out,locks):cmd.extend(("--bind",path,path))
    cmd+=["--chdir",src,"--",sys.executable,"-u","scripts/"+script+".py",*args,out]
    if a.swap is not None and job=="external":cmd.append("--swap")
    with (out/"log").open("x") as f:
        ret=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                           env=dict(os.environ,TMPDIR=str(tmp)),timeout=3600)
    if ret.returncode:raise RuntimeError((out/"log").read_text()[-2300:])
    print(job,sha256_file(out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",choices=("external","replay","fit","wiki","play","diag-wiki","diag-play","probe","screen20"))
    p.add_argument("--training-from",type=Path)
    p.add_argument("--swap",type=Path,help="prior frozen language-study root; enable the equal-byte study")
    for k in ("parent","study","external","anchor","model","crc"):p.add_argument(k,type=Path)
    launch(p.parse_args())
