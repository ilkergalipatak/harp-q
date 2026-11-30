"""Verify actual queued extents, bytes, output equivalence, repeat order and latency gate."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_qcompact import archive,compare_outputs,read,require,verify_admission,GPU
from audit_qscan import LIB,PRIOR
from harpq.qcompact import clock_summary
from harpq.qresident import check_memory
from harpq.qscan import check_queue

JOBS=("band-0-single-exact","band-0-eight-exact","band-1-eight-exact","band-1-single-exact")
SCAN=("versus-0-scan-ahead","versus-0-eight-exact","versus-1-eight-exact","versus-1-scan-ahead")


def audit(root,prev,pins,*,scan=False):
    oracle=read(root/"band-oracle/result.json",pins[0]);old=read(prev/"result.json",PRIOR)
    verify_admission(GPU,oracle["idle"])
    require(all(oracle[k]==old[k] for k in ("gpu","map","manifest","probe")))
    times={};extents={};proof={};baseline={};peaks={}
    for tag,pin in zip(SCAN if scan else JOBS,pins[1:],strict=True):
        rep=int(tag.split("-")[1]);arm=tag.split("-")[2]
        r=read(root/tag/"result.json",pin);verify_admission(GPU,r["idle"]);check_memory(r,"large","row")
        require(all(r[k]==old[k] for k in ("gpu","map","manifest","probe","index","kernel","mode","budget","pool",
            "shared_gpu","host_kernel","host_study","package","placement","static_gpu","threads")))
        require(r["rep"]==rep and r.get("up_band_pages",1)==(8 if arm=="eight" else 1)
                and r.get("leaf_queue_kernel")== (None if arm=="scan" else LIB))
        peaks[tag]=[r["host_peak"],r["peak_reserved"]]
        for k in ("wiki","play"):
            p=r["panels"][k];gold=old["panels"][k];x,c=archive(root/tag/(k+".npz"),p["archive"])
            name=arm+"-"+k
            if rep:require(p["archive"]==baseline[name])
            else:baseline[name]=p["archive"]
            if arm!="eight":require(p["archive"]==gold["archive"])
            else:
                y=archive(root/"band-oracle"/(k+".npz"),oracle["archives"][k])
                proof[k]=compare_outputs(x,c,y)
                groups=c.reshape(12,32,59,8)
                require((groups[:,:,:,0]%8==0).all() and np.all(np.diff(groups.astype("i4"),axis=-1)==1))
            require(len(p["steps"])==12)
            for t,(s,o) in enumerate(zip(p["steps"],gold["steps"],strict=True)):
                require(s["ns"]>0 and s["next"]==int(x[t].argmax()) and
                        all(s[z]==o[z] for z in ("base","host_dot_io","embedding","sources","input")))
                if arm=="scan":
                    require(s["pages"]==[448<<20,59<<20,32] and
                            [row[0] for row in s["look"]]==(list(range(1,32)) if t else []))
                else:require(check_queue(c[t],s["leaf_queue"])==s["pages"] and s["pages"][:2]==[59<<20]*2)
                if t>=4:extents.setdefault(name,[]).append(s["pages"][2])
            times.setdefault(name,[]).append([s["ns"] for s in p["steps"]])
    cells={k:dict(**clock_summary(ns),rep_mean_ms=(np.asarray(ns)[:,4:].mean(1)/1e6).tolist(),
            extents=float(np.mean(extents[k]))) for k,ns in times.items()}
    opponent="scan" if scan else "single"
    speed={k:all(cells["eight-"+k][v]<=.9*cells[opponent+"-"+k][v] for v in ("mean_ms","p95_ms"))
           for k in ("wiki","play")}
    return dict(cells=cells,proof=proof,speed=speed,pass_all=all(speed.values()) and
                all(v["passed"] for v in proof.values()),pins=pins,peaks=peaks,forwards=96)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("prior",type=Path)
    p.add_argument("pins",nargs=5);p.add_argument("--scan",action="store_true");a=p.parse_args()
    print(json.dumps(audit(a.root,a.prior,a.pins,scan=a.scan),sort_keys=True,allow_nan=False))
