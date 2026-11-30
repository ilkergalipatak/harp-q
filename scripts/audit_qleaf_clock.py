"""Check balanced I/O trials against the live page counts; optional layout lower bound."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.qleaf_io import analyze,optimal_gap_bound
from qleaf_io_clock import PINS,PROOF,GPU


def audit_clock(root,plans):
    clock=json.loads(bound_bytes(root/"clock-study/out/clock.json",
        "17950c61fa9c7d2fa0a219cd76f45c9553ac614cf9cb79d270266fb191e90838",1<<20))
    if clock["proof"]!=PROOF or analyze(clock["rows"])!=clock["report"]:raise ValueError("wrong I/O trials")
    verify_admission(GPU,clock["idle"])
    extra={}
    for k,pin in zip(("wiki","play"),PINS[-2:],strict=True):
        rec=json.loads(bound_bytes(root/("read-"+k)/"result.json",pin,65536))
        for row in clock["rows"]:
            if row["panel"]==k and row["mode"]!="whole" and row["calls"]!=rec["rows"][row["pos"]]["extents"]:
                raise ValueError("different physical extents")
        if plans:
            ch=json.loads(bound_bytes(root/("choose-"+k)/"result.json",rec["choices"],65536))
            data=bound_bytes(root/("choose-"+k)/"w4.u16",ch["plans"]["4"],64*64*924*2)
            ids=np.frombuffer(data,"<u2").reshape(-1,924)
            costs=np.array([optimal_gap_bound(np.sort(row).astype("i8").tolist(),924//5) for row in ids])
            extra[k]=dict(positions=len(ids),median_min_extents=float(np.median(costs[:,0])),
                          mean_min_extents=float(costs[:,0].mean()),max_extra_pages=int(costs[:,1].max()))
    return dict(clock=clock["report"],optimal_at_1_2=extra)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--plans",action="store_true")
    a=p.parse_args();print(json.dumps(audit_clock(a.root,a.plans),sort_keys=True,allow_nan=False))
