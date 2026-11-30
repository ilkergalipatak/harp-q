"""Verify allocator cap, unchanged retained-prefix results and the uncapped original clock."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_selected import data
from audit_granite_rtn_cache import MANIFEST,SLOTS

CAP=640<<20
CACHES=("frequency2","frequency4")
PHYSICAL=("f0bc9a449b52a40e0c9706eeb61df5d8e197154f3d4d0b13d6c1ae3986b09dc5",
          "f221c3b31319dd45b100f64df872b88972c2281837177e31b18e2fd33ee916d1")


def audit(root,pins):
    require(len(pins)==7,"two receipts per cache, one cap rejection/acceptance, two native clocks")
    cr=root.parent;gr=cr.parent.parent;native_report=read(gr/"audit.json","29488bb71d999ea8dd8e3ec3a727d1b1715fe7d1444f0b0a885fb4135a9459a4")
    dense=read(gr/"original/result.json",native_report["pins"][0]);z=data(gr/"original/logits.npy",dense["logits"])
    require(z.shape==(14,49152) and np.isfinite(z).all(),"original scores")
    truth=np.asarray([sha256(v.tobytes()).hexdigest() for v in z]).reshape(2,7).tolist()
    params=native_report["resident_parameters"][0]*2
    limited={};native=[];peaks=[]
    for i,cell in enumerate((*CACHES,"native-cap","native1","native2")):
        d=root/cell
        r=read(d/"admission.json",pins[2*i if i<2 else i+2])
        require((r["cell"],r["gpu"])==(cell if i<3 else "native",GPU),"wrong model or GPU")
        if i<3:
            p=r["probe"]
            require(p["limit"]==CAP and p["free_before"]>3*(1<<30) and p["device_total"]>=p["free_before"]
                    and p["probe_bytes"]==[1<<20,CAP+(1<<20)],"cap was not tested")
        if i<2:
            ref=read(cr/cell/"result.json",PHYSICAL[i]);w=read(d/"result.json",pins[2*i+1])
            require(r["admitted"] and (w["manifest"],w["slots"],w["gpu"],w["cell"],w["period"])==
                    (MANIFEST,SLOTS,GPU,cell,-1) and all(w[k]==ref[k] for k in ("inputs","witness","shared","host_staging","ns")),
                    "cache changed at cap")
            peak=max(m["peak_reserved"] for m in w["memory"])
            require(0<peak<=CAP and all(0<m["peak_cuda"]<=m["peak_reserved"] for m in w["memory"]),"exceeded cap")
            limited[cell]=dict(peak_reserved=peak,peak_cuda=max(m["peak_cuda"] for m in w["memory"]))
        elif i==2:
            if not r["admitted"]:
                require(r["exception"] in ("OutOfMemoryError","CUDAOutOfMemoryError") and
                        r["at"]=="original model placement","not an allocator rejection")
            else:require(r["param_bytes"]==params,"wrong resident parameters")
            original_admitted=r["admitted"]
        else:
            require(r["admitted"] and r["probe"] is None and r["witness"]==truth and
                    r["inputs"]==np.asarray(dense["ids"]).reshape(2,7).tolist() and r["param_bytes"]==params and
                    r["reserved"]>=r["cuda"]>=params,"original dense comparator diverged")
            ns=np.asarray(r["ns"]);require(ns.shape==(4,2,7) and np.isfinite(ns).all() and ns.min()>0,"invalid timings")
            native.append(ns/1e6);peaks.append([r["cuda"],r["reserved"]])
    native=np.stack(native);cells=[]
    for q in (0,1):
        v=native[:,:,q,4:]
        cells.append(dict(n=v.size,mean_ms=float(v.mean()),p95_ms=float(np.quantile(v,.95)),
                          worker_means=v.mean(axis=(1,2)).tolist()))
    return dict(cap=CAP,limited=limited,original_admitted=original_admitted,native=cells,original_parameter_bytes=params,
                original_peaks=peaks,pins=pins)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs=7)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),allow_nan=False,sort_keys=True))
