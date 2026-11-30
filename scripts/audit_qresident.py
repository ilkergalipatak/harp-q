"""Replay every new step against the archived, dense-verified, native dynamic outputs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_qcompact import (archive,read,require,GPU,MANIFEST,MAP,FIT,PKG,LIB,
                            verify_admission,choose_slots,expected_step,depth,K,clock_summary)
from harpq.qresident import ARMS,INDEX,WIDTH,capacity,check_memory

PRIOR="27ff986f1b14ca93f46fc70661cada88cffd9638f8155ed18be5877c418ac504"

def layout(anchor,swap):
    idx=read(anchor/"packs/manifest.json",MANIFEST)["matrices"]
    idx.update(read(swap/"grouped/result.json",PKG)["matrices"])
    plan={n:(2 if n.endswith(".up_proj") else 4 if n.endswith(".down_proj") and
             int(n.split(".")[2]) in (1,24,29,30) else depth(n,"full")) for n in idx}
    return idx,plan

def audit(root,previous,swap,anchor,pins):
    previous=previous/"0-zero-sparse";old=read(previous/"result.json",PRIOR)
    refs={k:archive(previous/(k+".npz"),p["archive"]) for k,p in old["panels"].items()}
    idx,plan=layout(anchor,swap)
    times={};cells={};peaks={};traffic={};count=0
    runs=[(j,*arm) for j,arms in enumerate((ARMS,ARMS[::-1])) for arm in arms]
    for (j,b,placement,m),h in zip(runs,pins,strict=True):
        arm=f"{b}-{placement}-{m}";d=root/f"{j}-{arm}";r=read(d/"result.json",h)
        verify_admission(GPU,r["idle"]);check_memory(r,b,placement)
        require((r["gpu"],r["manifest"],r["package"],r["probe"],r["map"],r["kernel"],r["placement"],
                 r["mode"],r["rep"],r["budget"])==(GPU,MANIFEST,PKG,FIT,MAP,LIB,placement,m,j,b))
        row=placement=="row";require(r["shared_gpu"]==1049640960-(500<<20)*row and r["static_gpu"]==0
                                     and r["index"]==(INDEX if row else None))
        slots=choose_slots(idx,plan,*capacity(b,placement)[:2])
        require(r["pool"]=={tier:sum(n for w,_,n in slots.values() if w==tier) for tier in ("gpu","ram")})
        peaks.setdefault(arm,[]).append([r["host_peak"],r["peak_reserved"],r["gpu_allocated_peak"]])
        for k,(gold,choices) in refs.items():
            p=r["panels"][k];x,c=archive(d/(k+".npz"),p["archive"])
            require(np.array_equal(x.view("u4"),gold.view("u4")) and np.array_equal(c,choices) and len(p["steps"])==12)
            for t,s in enumerate(p["steps"]):
                require(s["ns"]>0 and s["input"]==old["panels"][k]["steps"][t]["input"] and
                        s["next"]==int(x[t].argmax()) and s["embedding"]==[WIDTH*row]*2)
                src={tier:sum(w==tier for w,_,_ in slots.values())*int(t>0) for tier in ("gpu","ram")}
                src["disk"]=224-sum(src.values());require(s["sources"]==src)
                counts=32 if m=="scan" else 32+int(np.count_nonzero(np.diff(np.sort(c[t].astype("i4"),axis=1),axis=1)!=1))
                pages=32*K*4096
                require(s["base"]==expected_step(idx,plan,slots,t>0) and
                        s["pages"]==[32*(14<<20) if m=="scan" else pages,pages,counts])
                if t==4:
                    v=[sum(s[z][i] for z in ("base","pages","embedding")) for i in (0,1)]
                    require(traffic.setdefault(arm,dict(file=v[0],h2d=v[1],base_file=s["base"][0],sources=src))
                            ==dict(file=v[0],h2d=v[1],base_file=s["base"][0],sources=src))
                count+=1
            runs_k=times.setdefault((arm,k),[]);runs_k.append([s["ns"] for s in p["steps"]])
            if j:
                v=clock_summary(runs_k);v["rep_mean_ms"]=(np.asarray(runs_k)[:,4:].mean(1)/1e6).tolist()
                cells.setdefault(arm,{})[k]=v
    gates={}
    for b in ("small","large"):
        for k in refs:
            a=cells[b+"-row-sparse"][k]
            gates[b+"-"+k]={other:all(a[v]<=(.9 if other=="full-sparse" else 1)*cells[b+"-"+other][k][v]
                for v in ("mean_ms","p95_ms")) for other in ("full-sparse","row-scan")}
    return dict(forwards=count,cells=cells,traffic=traffic,peaks=peaks,gates=gates)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("root","previous","swap","anchor"):p.add_argument(k,type=Path)
    p.add_argument("pins",nargs=2*len(ARMS));a=p.parse_args()
    print(json.dumps(audit(a.root,a.previous,a.swap,a.anchor,a.pins),sort_keys=True,allow_nan=False))
