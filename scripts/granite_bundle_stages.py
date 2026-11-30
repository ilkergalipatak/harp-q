"""Offline layout-only conversion. Original pack and manifests are read-only inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from harpq.granite_extent import bundle
from harpq.granite_progressive import name_for
from harpq.granite_rtn_wire import projection_bill

INVENTORY="9666edfb9cb5d49f72fe625547fe69d09432165c1d02a1df6641c01a1622951d"


def build(index,pack,out):
    with index.open("rb") as f:raw=f.read(600001)
    if len(raw)>600000 or sha256(raw).hexdigest()!=INVENTORY:raise ValueError("unsealed inventory")
    rows=raw.decode("ascii").splitlines()
    if len(rows)!=24*32*2:raise ValueError("incomplete inventory")
    out.mkdir()  # refuse reuse, including after interrupted conversion
    inventory={};total=0
    for l in range(24):
        for e in range(32):
            for p,part in enumerate(("input","output")):
                name=name_for(l,e,part);tag,*pins=rows[(l*32+e)*2+p].split()
                if tag!=name:raise ValueError("inventory order")
                file=name+".hqge1"
                inventory[file]=bundle(pack,out/file,l,e,part,pins)
                total+=projection_bill(part,4)[0]
    manifest=out/"bundle.json"
    with manifest.open("x") as f:
        json.dump(dict(format="HQGE1",source=INVENTORY,bytes=total,files=inventory),f,sort_keys=True)
    print(len(inventory),total,sha256(manifest.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inventory","pack","out"):p.add_argument(k,type=Path)
    a=p.parse_args();build(a.inventory,a.pack,a.out)
