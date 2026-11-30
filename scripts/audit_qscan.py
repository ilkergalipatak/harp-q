"""Replay the large host-down model clocks and check all outputs against a sealed control."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_qcompact import archive,read,require,GPU,verify_admission
from harpq.integrity import sha256_file
from harpq.qcompact import clock_summary
from harpq.qresident import check_memory
from harpq.qscan import account

PRIOR="d5b50d1f10e0f9e30faa0c5ac1e132394fe3dc2269bfc20ceb13296e2c5d8797"
JOBS=["scan-0-original","scan-0-probe","scan-1-probe","scan-1-original"]

def audit(root,previous,pins,jobs=JOBS):
    old=read(previous/"result.json",PRIOR);times={};detail={};peaks={};runs={}
    for tag,pin in zip(jobs,pins,strict=True):
        r=read(root/tag/"result.json",pin);runs[tag]=pin
        verify_admission(GPU,r["idle"]);check_memory(r,"large","row")
        require(r["rep"]==int(tag.split("-")[1]) and r["gpu"]==GPU and
                all(r[k]==old[k] for k in ("manifest","probe","gpu","map","index","kernel","mode","budget","pool",
                    "shared_gpu","host_kernel","host_study","package","placement","static_gpu","threads")))
        arm=tag.split("-")[-1];peaks[tag]=[r["host_peak"],r["peak_reserved"]];require(set(r["panels"])=={"wiki","play"})
        for k,p in r["panels"].items():
            gold=old["panels"][k]
            require(sha256_file(root/tag/(k+".npz"))==p["archive"]==gold["archive"])
            x,_=archive(previous/(k+".npz"),gold["archive"])
            require(len(p["steps"])==12)
            for t,(s,o) in enumerate(zip(p["steps"],gold["steps"],strict=True)):
                require(s["ns"]>0 and s["next"]==int(x[t].argmax()) and all(s[z]==o[z] for z in
                    ("base","pages","host_dot_io","embedding","sources","input","next")))
                require((s["repack_ns"]>0 if not t else s["repack_ns"]==0) and ("scan_spans" in s)==(arm=="probe"))
                if arm=="probe":
                    v=account(s["scan_spans"],s["ns"])
                    if t>=4:detail.setdefault(k,[]).append(v)
            times.setdefault(arm+"-"+k,[]).append([s["ns"] for s in p["steps"]])
    cells={}
    for k,ns in times.items():
        cells[k]=clock_summary(ns)
        cells[k]["rep_mean_ms"]=(np.asarray(ns)[:,4:].mean(1)/1e6).tolist()
    phases={k:{z:dict(mean_ms=float(np.mean([s[z] for s in v])/1e6),
                         p95_ms=float(np.quantile([s[z] for s in v],.95)/1e6)) for z in v[0]} for k,v in detail.items()}
    require(all(len(v)==16 for v in detail.values()))
    return dict(cells=cells,phases=phases,peaks=peaks,pins=runs,forwards=len(runs)*24)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("previous",type=Path)
    p.add_argument("pins",nargs="+");a=p.parse_args()
    print(json.dumps(audit(a.root,a.previous,a.pins),sort_keys=True,allow_nan=False))
