"""Fetch eight allow-listed public files; no auth, alternative checkpoints or dataset."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from harpq.marian_assets import FILES,REPO,REVISION,verify_asset


def fetch(root):
    root.mkdir(mode=0o700,exist_ok=True)
    if root.is_symlink() or any(p.name not in FILES for p in root.iterdir()):raise ValueError("not an asset directory")
    result={}
    for name,(size,pin) in FILES.items():
        dst=root/name
        if not dst.exists():
            url=f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true"
            with NamedTemporaryFile(dir=root,delete=False) as f:
                tmp=Path(f.name)
                try:
                    with urlopen(url,timeout=90) as response:
                        if not response.geturl().startswith("https://"):raise RuntimeError("insecure redirect")
                        left=size
                        while left:
                            b=response.read(min(left,1<<20))
                            if not b:raise RuntimeError("short object")
                            f.write(b);left-=len(b)
                        if response.read(1):raise RuntimeError("overlong object")
                    f.flush();verify_asset(tmp,size,pin)
                    # Do not clobber any pre-existing destination.
                    dst.hardlink_to(tmp)
                finally:tmp.unlink(missing_ok=True)
        result[name]=verify_asset(dst,size,pin);print("verified",name,size,flush=True)
    return dict(repo=REPO,revision=REVISION,license="cc-by-4.0",
                total_bytes=sum(s for s,_ in FILES.values()),sha256=result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("assets",type=Path);p.add_argument("receipt",type=Path)
    a=p.parse_args();r=fetch(a.assets)
    with a.receipt.open("x") as f:json.dump(r,f,sort_keys=True)
