"""Offline HQGP1 layout conversion, no requantization or replacement of published files."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from granite_bundle_stages import INVENTORY
from granite_pair_fixture import sizes
from harpq.granite_progressive import name_for
from harpq.lazy_experts import bound_bytes
from harpq.integrity import sha256_file


def export_one(pack,dest,names,pins):
    h=sha256()
    with NamedTemporaryFile(dir=dest.parent) as tmp:
        for s,pair in enumerate(sizes()):
            for p,n in enumerate(pair):
                image=bound_bytes(pack/f"{names[p]}.{s}",pins[p][s],n)
                if len(image)!=n:raise ValueError("short expert stage")
                tmp.write(image);h.update(image)
        tmp.flush();os.link(tmp.name,dest)
    return h.hexdigest()


def export(index,pack,out):
    entries=bound_bytes(index,INVENTORY,600000).decode("ascii").splitlines()
    if len(entries)!=24*32*2:raise ValueError("wrong inventory length")
    out.mkdir();files={};total=0
    for l in range(24):
        for e in range(32):
            i=2*(32*l+e);names=[name_for(l,e,p) for p in ("input","output")]
            rows=[r.split() for r in entries[i:i+2]]
            if any(len(row)!=5 or row[0]!=n for n,row in zip(names,rows)):raise ValueError("wrong identities")
            dest=out/(names[0]+".hqgp1")
            digest=export_one(pack,dest,names,[r[1:] for r in rows])
            if sha256_file(dest)!=digest:raise ValueError("reopened pair differs")
            files[dest.name]=digest;total+=dest.stat().st_size
    if total!=1484783616:raise ValueError("unexpected model bytes")
    with (out/"bundle.json").open("x") as f:json.dump(dict(format="HQGP1",source=INVENTORY,
                                                           bytes=total,files=files),f,sort_keys=True)
    print(len(files),total,sha256_file(out/"bundle.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("index","pack","out"):p.add_argument(k,type=Path)
    a=p.parse_args();export(a.index,a.pack,a.out)
