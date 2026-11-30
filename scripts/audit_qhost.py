"""Offline clocks, placement receipts and paired vocabulary/page replay; no CUDA or weights."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_qcompact import archive,compare_outputs,read,require,GPU,MANIFEST,MAP,FIT,PKG,LIB,verify_admission
from harpq.qcompact import clock_summary
from harpq.qresident import check_memory
from harpq.qhost import host_bill

PRIOR="9549f40321c1831288139bd02772496aad9f1afef88671f13133cfc708165986"
CAP="ddc44f84adbd88c58bf2b77eababd54123559549e184a910f4a3ded613321675"
SO="d9c7152da3e0b70a79a1096b541470a27745f24ac4bae731c8c89b3295e016a4"
MICRO=[f"{j}-{arm}" for j in (0,1) for arm in (("staged","host","pinned") if not j else ("pinned","host","staged"))]
FULL=["full-0-gpu","full-0-host","full-1-host","full-1-gpu"]

def audit(root,previous,pins):
    old=read(previous/"result.json",PRIOR);cap=read(root/"capture/result.json",CAP)
    verify_admission(GPU,cap["idle"]);check_memory(cap,"large","row")
    refs={k:archive(previous/(k+".npz"),p["archive"]) for k,p in old["panels"].items()}
    require(all(cap["panels"][k]["archive"]==old["panels"][k]["archive"] for k in refs))
    require([cap["panels"][k]["down"] for k in ("wiki","play")]==[
        "a27aa7b9690144daf8c95759573ab770855f2991af0c17604f5287e9aaba9b4b",
        "61a5fbd9822db88b49a6f844480a4fc282e865723a0b4fec6d7ed1ce87bdd061"])
    require(len(pins)==10);counts=dict(zip(MICRO+FULL,pins,strict=True))
    clocks={};fill={};peak={};error=[0.,0.,0.];deltas={};hashes={};traffic={};cold={}
    for tag in MICRO+FULL:
        d=root/tag;r=read(d/"result.json",counts[tag]);arm=tag.split("-")[-1];full=tag in FULL
        verify_admission(GPU,r["idle"])
        require(r["gpu"]==GPU and r["rep"]==int(tag.split("-")[-2]) and r["threads"]==8 and r["manifest"]==MANIFEST and r["kernel"]==LIB)
        require(set(r["panels"])==set(refs))
        if full:
            check_memory(r,"large","row")
            require(r["pool"]==old["pool"] and r["host_study"] and r["shared_gpu"]==old["shared_gpu"]
                and (r["map"],r["probe"],r["package"],r["index"],r["mode"],r["placement"],r["budget"])==
                    (MAP,FIT,PKG,old["index"],"scan","row","large") and r["host_kernel"]==(SO if arm=="host" else None))
        else:
            require(r["capture"]==CAP and r["host_lib"]==SO and r["weight_bytes"]==1497366528 and
                    r["admission_read"]==1510473728 and r["swap_cap"]==0 and
                    r["weight_bytes"]<=r["host_peak"]<=r["host_cap"]==4<<30 and r["events"]["oom"]==r["events"]["oom_kill"]==0)
            require(len(r["fill_ns"])==32 and min(r["fill_ns"])>0)
            fill[tag]=sum(r["fill_ns"])/1e6
        peak[tag]=[r["host_peak"],r["peak_reserved"] if full else r["gpu_peak"]]
        for k,p in r["panels"].items():
            if full:
                x,c=archive(d/(k+".npz"),p["archive"])
                require(p["archive"]==hashes.setdefault(arm+"-"+k,p["archive"]))
                bits=bool(np.array_equal(x.view("u4"),refs[k][0].view("u4")))
                v=compare_outputs(x,c,refs[k]);v.update(bitwise_logits=bits)
                deltas[arm+"-"+k]=v
                if arm=="gpu":require(bits and not v["rank_differences"])
                rows=p["steps"]
            else:rows=p
            require(len(rows)==12)
            for t,s in enumerate(rows):
                require(type(s["ns"])==int and s["ns"]>0)
                if not full:
                    ishost=arm=="host"
                    require((s["h2d"],s["d2h"])==((524288,1835008) if ishost else (1497366528,0)))
                    e=[s[v] for v in ("relative","scaled","max_abs")]
                    require(np.isfinite(e).all() and min(e)>=0 and e[0]<=1e-5 and e[1]<=2e-4 and (ishost or max(e)==0))
                    error=[max(u,v) for u,v in zip(error,e)]
                else:
                    o=old["panels"][k]["steps"][t]
                    require(all(s[z]==o[z] for z in ("sources","input","embedding","pages")) and s["next"]==int(x[t].argmax()))
                    base,extra=o["base"],[0,0]
                    if arm=="host":
                        base,extra=host_bill(t>0,base,32*int(t>0),1497366528*int(t>0))
                        require(s["host_dot_io"]==extra and (s["repack_ns"]>0 if t==0 else s["repack_ns"]==0))
                        if not t:cold[tag+"-"+k]=s["repack_ns"]/1e6
                    require(s["base"]==base)
                    if t:
                        bill=[sum(s[z][i] for z in ("base","pages","embedding")) for i in (0,1)]
                        bill[1]+=extra[1];bill.append(extra[0])
                        require(traffic.setdefault(arm,bill)==bill)
            clocks.setdefault(("full-" if full else "")+arm+"-"+k,[]).append([s["ns"] for s in rows])
    cells={}
    for name,ns in clocks.items():
        v=np.array(ns)/1e6;require(v.shape==(2,12))
        full=name.startswith("full-");warm=v[:,4:] if full else v
        cells[name]=(clock_summary(ns) if full else dict(mean_ms=float(warm.mean()),p95_ms=float(np.quantile(warm,.95))))
        cells[name]["rep_mean_ms"]=warm.mean(axis=1).tolist()
    gates={}
    for k in refs:
        gates["micro-"+k]=all(cells["host-"+k][z]<=factor*cells[a+"-"+k][z] for a,factor in
                               (("staged",.9),("pinned",1.)) for z in ("mean_ms","p95_ms"))
        v=deltas["host-"+k]
        gates["full-quality-"+k]=not v["greedy_differences"] and not v["set_differences"] and v["max_abs"]<=2e-4
        gates["full-clock-"+k]=all(cells["full-host-"+k][z]<=.9*cells["full-gpu-"+k][z] for z in ("mean_ms","p95_ms"))
    return dict(gates=gates,cells=cells,full_traffic_file_h2d_hostdot_d2h=traffic,full_numerics=deltas,
                micro_error_relative_scaled_abs=error,micro_fill_ms=fill,cold_full_repack_ms=cold,peaks=peak,pins=counts)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("previous",type=Path)
    p.add_argument("pins",nargs=10);a=p.parse_args()
    print(json.dumps(audit(a.root,a.previous,a.pins),sort_keys=True,allow_nan=False))
