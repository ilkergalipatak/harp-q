"""Audit the complete locked four-arm 512-window run; never publish partial decisions."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_qlayer import read,require,check_micro,check_external
from harpq.lazy_experts import bound_bytes
from harpq.qconfirm import SEAL,PANEL,chunk_pin,decision


def audit(root,lang,anchor,pins,raw):
    seal=root/"panels/seal.json";f=read(seal,SEAL);s=f["starts"]
    ids=np.load(BytesIO(bound_bytes(root/"panels/ids.npy",PANEL,1<<20)),allow_pickle=False)
    require(len(pins)==16 and len(set(pins))==16 and ids.shape==(512,65) and ids.dtype==np.int64
            and f["seed"]==620403 and f["blocked"]==959 and len(s)==512 and min(np.diff(s))>=129)
    for j in range(32):
        require(all(j*334660//32<=v and v+65<=(j+1)*334660//32 for v in s[j*16:j*16+16]))
    scores={k:[] for k in ("micro","staticmicro","dynamic472","external")};counts=[]
    for j,rows in enumerate(np.split(ids,8)):
        pin=chunk_pin(seal,j)
        chunk=np.load(BytesIO(bound_bytes(root/"panels"/f"chunk-{j}.npy",pin,65536)),allow_pickle=False)
        require(np.array_equal(rows,chunk))
        d=root/f"external-{j}";e=read(d/"result.json",pins[j*2])
        scores["external"]+=check_external(d,e,chunk,pin,raw)
        m=read(root/f"micro-{j}/result.json",pins[j*2+1]);nr,w,_=check_micro(m,chunk,pin,lang,anchor)
        for k,v in w.items():scores[k]+=v
        counts.append(nr["micro"])
    return dict(panel=PANEL,seal=SEAL,pins=pins,windows=512,targets=32768,
                mean_ranges=float(np.mean(counts)),**decision(scores))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("root","lang","anchor"):p.add_argument(k,type=Path)
    p.add_argument("pins",nargs=16);p.add_argument("--raw",action="store_true");a=p.parse_args()
    print(json.dumps(audit(a.root,a.lang,a.anchor,a.pins,a.raw),sort_keys=True,allow_nan=False))
