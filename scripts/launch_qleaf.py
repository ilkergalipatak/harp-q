"""Role-limited Mistral catalog experiment. Direct reader sees no full W6 up or answers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file


def launch(a):
    src=a.study/"src";fit=a.study/"fit-fit"
    jobs=[("capture","fit"),("fit","fit")]+[(mode,arm) for arm in ("wiki","play") for mode in ("capture","choose","score")]
    if a.read:
        for arm,pin in zip(("wiki","play"),a.read,strict=True):
            path=a.study/("score-"+arm)/"result.json"
            if sha256_file(path)!=pin or not json.loads(path.read_bytes())["grade"]["passed"]:
                raise ValueError("both new panels must pass before physical read")
        jobs=[("read","wiki"),("read","play")]
    for mode,arm in jobs:
        cap=a.study/("capture-"+arm);ch=a.study/("choose-"+arm);out=a.study/(mode+"-"+arm)
        out.mkdir(mode=0o700);tmp=out/"tmp";tmp.mkdir(mode=0o700)
        panel=a.study/"panels"/(arm+".npy")
        ro=[Path(sys.prefix),a.parent/"lib",src,a.crc]
        args=[mode,arm,a.model,a.packs,a.crc,panel,out,a.layout,fit,cap,ch]
        if mode=="capture":ro.extend((a.packs,a.model,panel))
        else:
            ro.extend((cap,a.packs/"manifest.json",a.layout/"layout.json"))
            args.extend(("--capture-pin",sha256_file(cap/"result.json")))
            for role,depth in (("gate",2),("up",{"fit":3,"score":3,"choose":0,"read":2}[mode])):
                ro.extend(a.layout/f"model.layers.2.mlp.{role}_proj.{n}" for n in range(depth))
            if mode in ("score","read"):
                ro.extend((fit/"result.json",ch,a.layout/"order.u16"))
                ro.extend(a.packs/f"model.layers.2.mlp.down_proj.{n}" for n in range(3))
                args.extend(("--fit-pin",sha256_file(fit/"result.json"),"--choice-pin",sha256_file(ch/"result.json")))
            if mode=="read":ro.extend((fit/"pages.bin",fit/"catalog.bin"))
        cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
        for path in ro:cmd.extend(("--ro-bind",path,path))
        for path in (out,Path.home()/".cache/harpq-gpu-locks"):cmd.extend(("--bind",path,path))
        cmd+=["--chdir",src,"--",sys.executable,"-u","scripts/qleaf_study.py",*args]
        print("start",out.name,flush=True)
        with (out/"log").open("x") as f:
            try:subprocess.run(cmd,env=dict(os.environ,TMPDIR=str(tmp)),stdout=f,stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL,check=True,timeout=1200)
            except subprocess.CalledProcessError:
                print((out/"log").read_text()[-3000:],flush=True);raise
        print("done",out.name,sha256_file(out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("parent","study","model","packs","crc","layout"):p.add_argument(k,type=Path)
    p.add_argument("--read",nargs=2,metavar=("WIKI_SCORE_SHA","PLAY_SCORE_SHA"));launch(p.parse_args())
