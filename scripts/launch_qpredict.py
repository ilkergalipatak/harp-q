"""Run physical GPU 0 workers serially with only the files allowed for that role."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file


def launch(a):
    src=a.study/"src"
    for mode,arm in (("capture","fit"),("fit","fit"),("capture","wiki"),("choose","wiki"),("score","wiki"),
                     ("capture","play"),("choose","play"),("score","play")):
        cap=a.study/("capture-"+arm);fit=a.study/"fit-fit";choice=a.study/("choose-"+arm)
        panel=a.study/"panels"/(arm+".npy");out=a.study/(mode+"-"+arm)
        out.mkdir(mode=0o700);tmp=out/"tmp";tmp.mkdir(mode=0o700)
        ro=[Path(sys.prefix),a.parent/"lib",src,a.crc]
        args=[mode,arm,a.model,a.packs,a.crc,panel,out,a.layout]
        if mode=="capture":ro.extend([panel,a.model,a.packs])
        else:
            ro.extend([cap,a.layout/"layout.json",a.packs/"manifest.json"])
            args.extend(["--capture",cap,"--capture-pin",sha256_file(cap/"result.json")])
            for role,n in (("gate",2),("up",0 if mode=="choose" else 3)):
                ro.extend(a.layout/f"model.layers.2.mlp.{role}_proj.{i}" for i in range(n))
            if mode in ("choose","score"):
                ro.append(fit)
                args.extend(["--fit",fit,"--fit-pin",sha256_file(fit/"result.json")])
            if mode=="score":
                ro.extend([choice,a.layout/"order.u16"])
                ro.extend(a.packs/f"model.layers.2.mlp.down_proj.{i}" for i in range(3))
                args.extend(["--choices",choice,"--choice-pin",sha256_file(choice/"result.json")])
        cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
        for path in ro:cmd.extend(("--ro-bind",path,path))
        for path in (out,Path.home()/".cache/harpq-gpu-locks"):cmd.extend(("--bind",path,path))
        cmd+=["--chdir",src,"--",sys.executable,"-u","scripts/qpredict_study.py",*args]
        print("start",mode,arm,flush=True)
        with (out/"log").open("x") as f:
            try:subprocess.run(cmd,env=dict(os.environ,TMPDIR=str(tmp)),stdout=f,stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL,check=True,timeout=1200)
            except subprocess.CalledProcessError:
                print((out/"log").read_text()[-3000:],flush=True);raise
        print("done",out.name,sha256_file(out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("parent","study","model","packs","crc","layout"):p.add_argument(k,type=Path)
    launch(p.parse_args())
