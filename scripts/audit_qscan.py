"""Replay the large host-down model clocks and check all outputs against a sealed control."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_qcompact import archive,read,require,GPU,verify_admission
from harpq.integrity import sha256_file
from harpq.qcompact import clock_summary
from harpq.qresident import check_memory
from harpq.qscan import account,check_queue

PRIOR="d5b50d1f10e0f9e30faa0c5ac1e132394fe3dc2269bfc20ceb13296e2c5d8797"
JOBS=["scan-0-original","scan-0-probe","scan-1-probe","scan-1-original"]
LOOK=["look-0-original","look-0-ahead","look-1-ahead","look-1-original"]
QUEUE=["queue-0-ahead","queue-0-exact","queue-1-exact","queue-1-ahead"]
SAME=["same-0-serial","same-0-exact","same-1-exact","same-1-serial"]
LIB="bad5951d540e4fdadccaf461647a8f7abe5e84664d8d57b6df5f36f6d6f2ed92"

def audit(root,previous,pins,jobs=JOBS):
    old=read(previous/"result.json",PRIOR);times={};detail={};peaks={};runs={};look={};queue={}
    for tag,pin in zip(jobs,pins,strict=True):
        r=read(root/tag/"result.json",pin);runs[tag]=pin
        verify_admission(GPU,r["idle"]);check_memory(r,"large","row")
        require(r["rep"]==int(tag.split("-")[1]) and r["gpu"]==GPU and
                all(r[k]==old[k] for k in ("manifest","probe","gpu","map","index","kernel","mode","budget","pool",
                    "shared_gpu","host_kernel","host_study","package","placement","static_gpu","threads")))
        arm=tag.split("-")[-1];peaks[tag]=[r["host_peak"],r["peak_reserved"]];require(set(r["panels"])=={"wiki","play"})
        require(r.get("leaf_queue_kernel")== (LIB if arm=="exact" else None))
        require(r.get("serial_exact",False)==(arm=="serial"))
        for k,p in r["panels"].items():
            gold=old["panels"][k]
            require(sha256_file(root/tag/(k+".npz"))==p["archive"]==gold["archive"])
            x,c=archive(previous/(k+".npz"),gold["archive"])
            require(len(p["steps"])==12)
            for t,(s,o) in enumerate(zip(p["steps"],gold["steps"],strict=True)):
                require(s["ns"]>0 and s["next"]==int(x[t].argmax()) and all(s[z]==o[z] for z in
                    ("base","host_dot_io","embedding","sources","input","next")))
                require(("leaf_queue" in s)==(arm=="exact"))
                if arm=="exact":
                    q=s["leaf_queue"];require(check_queue(c[t],q)==s["pages"])
                    if t>=4:queue.setdefault(k,[]).append([sum(v[1] for v in q),sum(v[2] for v in q),max(v[3] for v in q)])
                elif arm=="serial":
                    counts=32+int(np.count_nonzero(np.diff(np.sort(c[t].astype("i4"),axis=1),axis=1)!=1))
                    require(s["pages"]==[32*472*4096,32*472*4096,counts])
                else:require(s["pages"]==o["pages"])
                require((s["repack_ns"]>0 if not t else s["repack_ns"]==0) and ("scan_spans" in s)==(arm=="probe"))
                require(("look" in s)==(arm=="ahead"))
                if arm=="ahead":
                    v=s["look"];require([r[0] for r in v]==(list(range(1,32)) if t else []))
                    require(all(len(r)==4 and all(type(x)==int and x>=0 for x in r) and r[1]>=r[2] and r[3]>=r[2] for r in v))
                    if t>=4:look.setdefault(k,[]).append(np.asarray(v).sum(0)[1:].tolist())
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
    waits={k:dict(zip(("read","inside_wait","future_wait"),(np.mean(v,axis=0)/1e6).tolist(),strict=True)) for k,v in look.items()}
    volumes={k:np.mean(v,axis=0).tolist() for k,v in queue.items()}
    return dict(cells=cells,phases=phases,peaks=peaks,pins=runs,forwards=len(runs)*24,
        **({"look_ms":waits} if waits else {}),**({"queue_extents_submits_depth":volumes} if volumes else {}))

if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("previous",type=Path)
    p.add_argument("pins",nargs="+");which=p.add_mutually_exclusive_group()
    which.add_argument("--look",action="store_true");which.add_argument("--queue",action="store_true")
    which.add_argument("--same",action="store_true");a=p.parse_args()
    jobs=SAME if a.same else QUEUE if a.queue else LOOK if a.look else JOBS
    print(json.dumps(audit(a.root,a.previous,a.pins,jobs),sort_keys=True,allow_nan=False))
