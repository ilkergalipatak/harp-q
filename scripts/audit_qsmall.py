"""Reconcile second-budget per-token weight traffic, clocks, capacity and dense outputs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_qcompact import archive,compare_outputs,read,require,verify_admission,GPU
from audit_qscan import LIB
from harpq.qcompact import clock_summary
from harpq.qresident import check_memory
from harpq.qscan import check_queue
from harpq.qsmall import jobs,warm_traffic

ORACLE="27b284a259e006177cc9551f3ba8813c9799142913f40028dd8988a9f42265b8"
PRIOR="89557f8c5a1af00fff7f5bf4e44d2b37d594ff77e7ff9a18deacee9621e3be41"


def audit(root,oracle,prev,pins):
    witness=read(oracle/"result.json",ORACLE);old=read(prev/"result.json",PRIOR)
    verify_admission(GPU,witness["idle"]);verify_admission(GPU,old["idle"])
    require(all(witness[k]==old[k] for k in ("gpu","manifest","map","probe")))
    times={};ranges={};proof={};first={};traffic={};peaks={}
    for (tag,_,_,rep,_),pin in zip(jobs(),pins,strict=True):
        r=read(root/tag/"result.json",pin);arm=tag.split("-")[2]
        require(r["rep"]==rep and r["threads"]==8 and r["host_kernel"] is None and r["host_study"])
        verify_admission(GPU,r["idle"]);check_memory(r,"small","row")
        require(all(r[k]==old[k] for k in ("gpu","map","manifest","probe","index","kernel","mode","budget",
               "pool","shared_gpu","package","placement","static_gpu","gpu_allocator_cap","host_cap","swap_cap")))
        require(r.get("up_band_pages",1)==(8 if arm=="eight" else 1) and
                r.get("leaf_queue_kernel")== (None if arm=="scan" else LIB))
        peaks[tag]=[r["host_peak"],r["peak_reserved"]]
        for k in ("wiki","play"):
            name=arm+"-"+k;p=r["panels"][k];gold=old["panels"][k]
            x,c=archive(root/tag/(k+".npz"),p["archive"])
            if rep:require(first[name]==p["archive"])
            else:first[name]=p["archive"]
            if arm!="eight":require(p["archive"]==gold["archive"])
            else:
                result=compare_outputs(x,c,archive(oracle/(k+".npz"),witness["archives"][k]))
                proof[k]=result;groups=c.reshape(12,32,59,8)
                require(np.all(groups[...,0]%8==0) and np.all(np.diff(groups.astype("i4"),axis=-1)==1))
            require(len(p["steps"])==12)
            for t,(s,o) in enumerate(zip(p["steps"],gold["steps"],strict=True)):
                require(s["ns"]>0 and s["next"]==int(x[t].argmax()) and "host_dot_io" not in s and
                        all(s[z]==o[z] for z in ("base","embedding","sources","input")))
                if arm=="scan":require(s["pages"]==[448<<20,59<<20,32] and "look" not in s)
                else:require(check_queue(c[t],s["leaf_queue"])==s["pages"] and s["pages"][:2]==[59<<20]*2)
                if t>=4:
                    ranges.setdefault(name,[]).append(s["pages"][2])
                    current=dict(file_and_h2d=list(warm_traffic(s)),base=s["base"],row=s["embedding"],
                                 up=s["pages"][:2],projections=s["sources"])
                    require(traffic.setdefault(name,current)==current)
            times.setdefault(name,[]).append([s["ns"] for s in p["steps"]])
    cells={k:dict(**clock_summary(t),rep_mean_ms=(np.asarray(t)[:,4:].mean(1)/1e6).tolist(),
                  extents=float(np.mean(ranges[k])),**traffic[k]) for k,t in times.items()}
    speed={other:{k:all(cells["eight-"+k][m]<=.9*cells[other+"-"+k][m] for m in ("mean_ms","p95_ms"))
                  for k in ("wiki","play")} for other in ("single","scan")}
    return dict(pins=pins,cells=cells,proof=proof,peaks=peaks,speed=speed,forwards=144,
                correct=all(v["passed"] for v in proof.values()))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("root","oracle","prev"):p.add_argument(k,type=Path)
    p.add_argument("pins",nargs=6);a=p.parse_args()
    print(json.dumps(audit(a.root,a.oracle,a.prev,a.pins),sort_keys=True,allow_nan=False))
