"""Audit fixed-band physical controls; dense reference operands never enter a worker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_marian_bands import GPU,SEAL,read,require
from audit_marian_clock import DOCS,ledger,parts
from audit_marian_wmt_teacher import CAL,PANEL
from harpq.integrity import sha256_file
from harpq.marian_band_cache import CAPS,CODE,FRAME_PAIR,receipt
from harpq.wmt_panel import paired

FIXED=[0,4,0,3,5,3]
FREE="2a4da302a03fb400e776cabaaa2a22249db47440a81e79a5675993110bc8cc5a"
TEACHER="eb122bb78c81c9a8d1a5fbce5b5dffbe028ab1a54009bde91592f5edc5365832"


def matrix_reference(six):
    seal=read(six/"core/seal.json",SEAL)
    require(read(six/"cal-run/result.json",CAL)["fixed"]==FIXED,"changed calibration")
    pins=[]
    for i,b in enumerate(FIXED):
        def load(tag):
            name=f"{tag}-{i}.npy";path=six/"oracle"/name
            require(sha256_file(path)==seal["oracle"][name],"changed independent dense fixture")
            v=np.load(path,allow_pickle=False)
            require(v.shape==(512,2048) and v.dtype==np.dtype("<f4") and np.isfinite(v).all(),"dense geometry")
            return v
        w=load("w4").copy(order="C");sl=slice(256*b,256*(b+1));w[:,sl]=load("w6")[:,sl]
        pins.append(sha256(w).hexdigest())
    return dict(core=SEAL,cal=CAL,fixed=FIXED,matrix_sha=pins)


def static_io(row,fixed,cell):
    n=len(row["ids"])
    require(n>0 and len(fixed)==6,"empty static history")
    if cell=="folded":
        require(row["resident_calls"]==[n]*6 and not {"bands","sources","ranges_sha","file_h2d"}.intersection(row),
                "unexpected selection or transfer on the resident path")
        return 0,0
    require(cell in ("narrow","wide"),"wrong static slots")
    bands=bytes(fixed)*n
    events=[[0,b*FRAME_PAIR,FRAME_PAIR,CODE] for b in fixed]+[[2,-1,0,0]]*(6*(n-1))
    require(row["bands"]==bands.hex() and all(row[k]==v for k,v in receipt(bands,events).items()),
            "not one verified cold read per layer followed by GPU hits")
    return tuple(row["file_h2d"])


def free_parity(ref,got):
    same=0;first=None
    for old,new in zip(ref,got,strict=True):
        require(old["id"]==new["id"],"free panel order")
        if old["ids"]==new["ids"] and old["capped"]==new["capped"]:same+=1
        elif first is None:first=old["id"]
    return dict(segments=len(got),exact_ids_and_stop=same,first_different=first,
                **{"pass":same==len(got)})


def teacher_parity(ref,got):
    errs=[];agree=0
    for old,new in zip(ref,got,strict=True):
        a=np.asarray(old["loss"],dtype="f8");b=np.asarray(new["loss"],dtype="f8")
        require(old["id"]==new["id"] and not new["capped"] and
                a.shape==b.shape==(len(old["top1"]),)==(len(new["ids"]),) and len(b)
                and np.isfinite(b).all() and min(b)>=0,"invalid paired teacher data")
        errs.append(np.abs(a-b));agree+=int(np.sum(np.asarray(old["top1"])==new["ids"]))
    e=np.concatenate(errs)
    return dict(targets=len(e),exact_top1=agree,max_abs_nll=float(e.max()),mean_abs_nll=float(e.mean()),
                **{"pass":bool(agree==len(e) and e.max()<=5e-4 and e.mean()<=1e-5)})


def audit(study,d,pins_path,matrix_pin):
    independent=read(d/"matrices.json",matrix_pin)
    require((independent["core"],independent["cal"],independent["fixed"])==(SEAL,CAL,FIXED)
            and len(independent["matrix_sha"])==6,"wrong independent weights")
    free=study/"free-v1";fm=read(free/"static/manifest.json",FREE)
    refs=list(parts(free/"static",fm));teacher=read(study/"teacher/static.json",TEACHER)["rows"]
    witness=read(free/"score-v1/witness.json",DOCS)
    pins=ledger(pins_path);cells=("narrow","wide","folded");arms=("stream","teacher-stream")
    require(set(pins)=={f"{c}/{a}/manifest.json" for a in arms for c in cells},"incomplete static workers")
    out={};groups=set()
    for c in cells:
        for arm in arms:
            key=f"{c}/{arm}";folder=d/key;m=read(folder/"manifest.json",pins[key+"/manifest.json"])
            is_teacher=arm==arms[1]
            require((m["arm"],m["teacher"],m["streamed"],m["fixed"],m["cache"],m["core"],m["cal"],
                     m["panel"],m["gpu"],m["torch"],m["static_control"])==
                    (arm,is_teacher,True,FIXED,c,SEAL,CAL,PANEL,GPU,"2.7.1+cu126","folded" if c=="folded" else "cached")
                    and m["view"]==("f4a0cd771b10a72b3a0ff51b447238c7d01622fcb10031ad41da4f32b999f8b1"
                                   if is_teacher else fm["view"]),"wrong engine or WMT view")
            ev=dict(line.split() for line in m["events"].splitlines())
            require(m["group"].startswith("run-") and m["group"] not in groups and m["host_cap"]==4<<30
                    and 0<m["peak"]<=4<<30 and m["torch_peak"]>0 and m["swap"]==0
                    and ev["oom"]==ev["oom_kill"]=="0","unqualified static scope")
            groups.add(m["group"]);got=list(parts(folder,m));bill=np.sum([static_io(row,FIXED,c) for row in got],axis=0)
            if c=="folded":
                for i,(r,b,h) in enumerate(zip(m["admission"],FIXED,independent["matrix_sha"],strict=True)):
                    require(r==dict(layer=i,band=b,extent=[[b*FRAME_PAIR,FRAME_PAIR]],matrix_sha=h,
                                    matrix_h2d=512*2048*4),"unmatched static matrix, extent or upload")
                require(m["retained_gpu_host_bytes"]==[0,0],"unexpected retained codes")
            else:require(m["retained_gpu_host_bytes"]==[6*CODE*s for s in CAPS[c]],"wrong fixed-code arenas")
            parity=teacher_parity(teacher,got) if is_teacher else free_parity(refs,got)
            out[key]=dict(parity=parity,decode_file_code_h2d=bill.tolist(),steps=sum(len(row["ids"]) for row in got),
                          admission_optional_file=6*FRAME_PAIR if c=="folded" else 0,
                          folded_matrix_h2d=6*512*2048*4 if c=="folded" else None,host_peak=m["peak"],
                          torch_peak=m["torch_peak"])
            if is_teacher:out[key]["dynamic_minus_physical_static"]=paired(
                witness["docs"],witness["target_counts"],witness["loss_sums"]["stream"],[sum(row["loss"]) for row in got])
    return dict(cells=out,scopes=len(groups),matrices=matrix_pin,quality_reference="dense-static",
                all_parity=all(v["parity"]["pass"] for v in out.values()),latency=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--study",type=Path)
    p.add_argument("--ledger",type=Path);p.add_argument("--matrices-sha");a=p.parse_args()
    if a.ledger:result=audit(a.study,a.root,a.ledger,a.matrices_sha)
    else:result=matrix_reference(a.root)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
