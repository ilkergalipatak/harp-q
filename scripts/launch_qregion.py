"""One catalog, one authenticated activation panel; physical worker cannot open dense up."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file


def launch(a):
    src=a.study/"src";locks=Path.home()/".cache/harpq-gpu-locks"
    for mode,arm in (("dense","wiki"),("physical","wiki"),("dense","play"),("physical","play")):
        out=a.study/(mode+"-"+arm);out.mkdir(mode=0o700);tmp=out/"tmp";tmp.mkdir(mode=0o700)
        paths=[src,Path(sys.prefix),a.parent/"lib",a.crc,a.leaf/"audit.json",
               a.leaf/("capture-"+arm),a.leaf/("read-"+arm)/"result.json",a.packs/"manifest.json",
               a.layout/"layout.json",a.layout/"order.u16"]
        for n,d in (("up",3 if mode=="dense" else 2),("gate",2)):
            paths.extend(a.layout/f"model.layers.2.mlp.{n}_proj.{i}" for i in range(d))
        paths.extend(a.packs/f"model.layers.2.mlp.down_proj.{i}" for i in range(3))
        if mode=="physical":paths.extend(a.leaf/"fit-fit"/n for n in ("catalog.bin","pages.bin"))
        cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
        for p in paths:cmd.extend(("--ro-bind",p,p))
        for p in (out,locks):cmd.extend(("--bind",p,p))
        cmd+=["--chdir",src,"--",sys.executable,"-u","scripts/qregion_device.py",mode,arm,
              a.study,a.leaf,a.packs,a.layout,a.crc,out]
        print("start",out.name,flush=True)
        with (out/"log").open("x") as log:
            try:subprocess.run(cmd,env=dict(os.environ,TMPDIR=str(tmp)),stdin=subprocess.DEVNULL,stdout=log,
                               stderr=subprocess.STDOUT,check=True,timeout=1800)
            except subprocess.CalledProcessError:
                print((out/"log").read_text()[-2500:],flush=True);raise
        print("done",out.name,sha256_file(out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("parent","study","leaf","packs","layout","crc"):p.add_argument(k,type=Path)
    launch(p.parse_args())
