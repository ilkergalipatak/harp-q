"""Validate calibration IDs, layer choice, static selections and dense-witness costs; no test set."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import numpy as np
from audit_qcompact import read,require,verify_admission,GPU,MAP,MANIFEST,FIT
from harpq.lazy_experts import bound_bytes
from harpq.qlang import depth
from harpq.qswap import PINS,bill,choose_layers,screen20_decision

def audit(root,swap,lang,anchor,pin):
    r=read(root/"screen20/result.json",pin);fit=read(swap/"probe/result.json",FIT)
    ids=np.load(BytesIO(bound_bytes(swap/"panels/fit.npy",PINS["fit"],65536)),allow_pickle=False)
    require(ids.shape==(32,65) and ids.dtype==np.int64 and r["job"]=="screen20" and
            (r["gpu"],r["panel"],r["fit"],r["map"],r["manifest"])==(GPU,PINS["fit"],FIT,MAP,MANIFEST) and
            r["host_cap"]==4<<30 and r["swap_cap"]==0)
    verify_admission(GPU,r["idle"])
    mats=read(anchor/"packs/manifest.json",MANIFEST)["matrices"]
    with np.load(BytesIO(bound_bytes(lang/"fit/maps.npz",MAP,2<<20)),allow_pickle=False) as z:s=z["s"]
    four,eight=[choose_layers(fit["control"],fit["probes"],count=n) for n in (4,8)]
    combos={"original":(472,four),"few4":(20,four),"few8":(20,eight),"fixed8":(20,eight)}
    require(set(combos)==set(r["arms"]) and len(mats)==224 and s.shape==(32,924))
    for arm,(k,ls) in combos.items():
        a=r["arms"][arm]
        need=sum(sum(m["size"][:(4 if n.endswith(".down_proj") and int(n.split(".")[2]) in ls else depth(n,"full"))])
                 for n,m in mats.items())
        require(a["read"]==need and a["pages"]==k and a["layers"]==ls and a["logical"]==bill(k,len(ls)) and
                a["calls"]==224 and set(a["selections"])==set(map(str,range(32))))
        for i,v in a["selections"].items():
            require(v["pages"]==2048*k and len(bytes.fromhex(v["hash"]))==32)
            if arm=="fixed8":
                require(v["hash"]==sha256(s[int(i),:k].astype("<u2").tobytes()*2048).hexdigest())
    w={k:a["windows"] for k,a in r["arms"].items()}
    return dict(pin=pin,selected=eight,**screen20_decision(w))

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("root","swap","lang","anchor"):p.add_argument(k,type=Path)
    p.add_argument("pin");a=p.parse_args()
    print(json.dumps(audit(a.root,a.swap,a.lang,a.anchor,a.pin),sort_keys=True,allow_nan=False))
