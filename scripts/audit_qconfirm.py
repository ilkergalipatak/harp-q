"""Audit the complete locked four-arm 512-window run; never publish partial decisions."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_qlayer import read,require,check_micro,check_external
from harpq.lazy_experts import bound_bytes
from harpq.qconfirm import SEAL,locked_panel,decision


def audited_windows(root,lang,anchor,pins,raw,second_seal=None):
    f=locked_panel(root/"panels/seal.json",second_seal)
    ids=np.load(BytesIO(bound_bytes(root/"panels/ids.npy",f["panel"],1<<20)),allow_pickle=False)
    require(len(pins)==16 and len(set(pins))==16 and ids.shape==(512,65) and ids.dtype==np.int64)
    scores={k:[] for k in ("micro","staticmicro","dynamic472","external")};counts=[]
    for j,rows in enumerate(np.split(ids,8)):
        pin=f["chunks"][j]
        chunk=np.load(BytesIO(bound_bytes(root/"panels"/f"chunk-{j}.npy",pin,65536)),allow_pickle=False)
        require(np.array_equal(rows,chunk))
        d=root/f"external-{j}";e=read(d/"result.json",pins[j*2])
        scores["external"]+=check_external(d,e,chunk,pin,raw)
        m=read(root/f"micro-{j}/result.json",pins[j*2+1]);nr,w,_=check_micro(m,chunk,pin,lang,anchor)
        for k,v in w.items():scores[k]+=v
        counts.append(nr["micro"])
    return f,scores,counts


def audit(root,lang,anchor,pins,raw,second_seal=None):
    f,scores,counts=audited_windows(root,lang,anchor,pins,raw,second_seal)
    return dict(panel=f["panel"],seal=second_seal or SEAL,pins=pins,windows=512,targets=32768,
                mean_ranges=float(np.mean(counts)),**decision(scores))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("root","lang","anchor"):p.add_argument(k,type=Path)
    p.add_argument("pins",nargs=16);p.add_argument("--raw",action="store_true")
    p.add_argument("--second-seal");a=p.parse_args()
    print(json.dumps(audit(a.root,a.lang,a.anchor,a.pins,a.raw,a.second_seal),sort_keys=True,allow_nan=False))
