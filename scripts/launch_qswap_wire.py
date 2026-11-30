"""Give the page worker no original up, BF16 shards, or unchosen W8 down files."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.qlang import depth
from qswap_wire import MANIFEST,PROBE


def launch(a):
    src=a.study/"src";group=a.study/"grouped";fit=a.study/"probe/result.json"
    maps=a.lang/"fit/maps.npz";locks=Path.home()/".cache/harpq-gpu-locks"
    index=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    layers=json.loads(bound_bytes(fit,PROBE,1<<20))["layers"]
    for mode,arm in (("dense","old"),("physical","old"),("dense","swap"),("physical","swap")):
        out=a.study/(mode+"-"+arm);out.mkdir(mode=0o700);tmp=out/"tmp";tmp.mkdir(mode=0o700)
        paths=[src,Path(sys.prefix),a.parent/"lib",maps,fit,a.crc,a.shared,a.packs/"manifest.json"]
        if mode=="physical":paths.append(group)
        for n in index:
            if mode=="physical" and n.endswith(".up_proj"):continue
            d=4 if n.endswith(".down_proj") and arm=="swap" and int(n.split(".")[2]) in layers else depth(n,"full")
            paths.extend(a.packs/(n+"."+str(stage)) for stage in range(d))
        cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
        for p in paths:cmd.extend(("--ro-bind",p,p))
        for p in (out,locks):cmd.extend(("--bind",p,p))
        cmd+=["--chdir",src,"--",sys.executable,"-u","scripts/qswap_wire.py",mode,arm,
              a.source,a.packs,group,a.shared,maps,fit,a.crc,out]
        with (out/"log").open("x") as f:
            res=subprocess.run(cmd,env=dict(os.environ,TMPDIR=str(tmp)),stdin=subprocess.DEVNULL,
                               stdout=f,stderr=subprocess.STDOUT,timeout=1200)
        if res.returncode:raise RuntimeError((out/"log").read_text()[-2400:])
        print(out.name,sha256_file(out/"result.json"),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("parent","study","lang","source","packs","shared","crc"):p.add_argument(k,type=Path)
    launch(p.parse_args())
