"""Offline reconstruction of base/optional traffic and numerical vs physical selection gates."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_qlang import MANIFEST,GPU,read,require
from harpq.anchor_residency import choose_slots,expected_step
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.qlang import depth
from harpq.qcompact import CELLS,K,limits,clock_summary,page_equivalence,prior_step_hits,extent_floor
from harpq.qswap import MAP,PINS

PKG="e0aacf6ee07ea5d4420bba757fe930653e386ad7c5de2a92fdd48efc9f4cfce0"
FIT="d431e6853e8b93caf55a77fa0145720bc3adcd6eaf3b6a981f049910b6c7d9f8"
LIB="e96500ce029fc3181341680f3955010864aea2adf3d644c940eb79c02595840f"

def archive(path,pin,positions=12):
    require(1<=positions<=63)
    with np.load(BytesIO(bound_bytes(path,pin,positions*(176<<10))),allow_pickle=False) as z:
        x,c=z["logits"],z["choices"]
    require(x.dtype==np.float32 and x.shape==(positions,32000) and np.isfinite(x).all()
            and c.dtype==np.uint16 and c.shape==(positions,32,K))
    return x,c


def compare_outputs(x,c,reference):
    y,p=reference
    require(x.shape==y.shape and c.shape==p.shape and c.shape[:2]==(len(x),32))
    e=x.astype("f8")-y
    mx=float(np.abs(e).max());rel=float((np.linalg.norm(e,axis=1)/np.linalg.norm(y,axis=1)).max())
    sets=ranks=pages=0;flips=[]
    for t in range(len(x)):
        for i in range(32):
            same,order=page_equivalence(c[t,i],p[t,i])
            if not same:
                n=len(set(map(int,c[t,i]))-set(map(int,p[t,i])));pages+=n;flips.append([t,i,n])
            sets+=int(not same);ranks+=int(not order)
    greedy=int((x.argmax(1)!=y.argmax(1)).sum())
    return dict(max_abs=mx,max_rel=rel,greedy_differences=greedy,set_differences=sets,
                rank_differences=ranks,substituted_pages=pages,flips=flips,
                passed=bool(mx<=.003 and rel<=1e-4 and not greedy and not sets))


def audit(root,swap,anchor,pins):
    jobs=[(j,b,m,f"{j}-{b}-{m}") for j,order in enumerate((CELLS,CELLS[::-1])) for b,m in order]
    require(len(pins)==1+len(jobs))
    o=read(root/"oracle/result.json",pins[0]);verify_admission(GPU,o["idle"])
    require((o["gpu"],o["manifest"],o["map"],o["probe"])==(GPU,MANIFEST,MAP,FIT))
    ref={k:archive(root/"oracle"/(k+".npz"),v) for k,v in o["archives"].items()}
    inputs={k:np.load(BytesIO(bound_bytes(swap/"panels"/(k+".npy"),PINS[k],65536)),allow_pickle=False)[0,:12] for k in ("wiki","play")}
    idx=read(anchor/"packs/manifest.json",MANIFEST)["matrices"].copy()
    idx.update(read(swap/"grouped/result.json",PKG)["matrices"])
    plan={n:(2 if n.endswith(".up_proj") else 4 if n.endswith(".down_proj") and int(n.split(".")[2]) in
             (1,24,29,30) else depth(n,"full")) for n in idx}
    raw={};summaries={};proof={};exact={};reserved={}
    for (j,b,m,tag),pin in zip(jobs,pins[1:],strict=True):
        d=root/tag;r=read(d/"result.json",pin);verify_admission(GPU,r["idle"])
        require((r["gpu"],r["manifest"],r["map"],r["probe"],r["package"],r["kernel"],r["rep"],r["budget"],r["mode"])==
                (GPU,MANIFEST,MAP,FIT,PKG,LIB,j,b,m))
        name=b+"-"+m;slots=choose_slots(idx,plan,*limits(b,m))
        require(r["pool"]=={tier:sum(n for w,_,n in slots.values() if w==tier) for tier in ("gpu","ram")})
        require(r["static_gpu"]==(32*K*4096 if m=="static" else 0) and r["shared_gpu"]==1049640960)
        reserved.setdefault(name,[]).append(r["peak_reserved"])
        for k in inputs:
            p=r["panels"][k];x,c=archive(d/(k+".npz"),p["archive"])
            ident=("static" if m=="static" else "dynamic")+"-"+k
            if ident not in exact:
                exact[ident]=(x,c);proof[ident]=compare_outputs(x,c,ref[ident])
            else:require(np.array_equal(x,exact[ident][0]) and np.array_equal(c,exact[ident][1]))
            require(len(p["steps"])==12)
            counts={tier:sum(w==tier for w,_,_ in slots.values()) for tier in ("gpu","ram")}
            for t,row in enumerate(p["steps"]):
                require(row["ns"]>0 and row["input"]==inputs[k][t] and row["next"]==int(x[t].argmax()))
                tiers={"gpu":counts["gpu"]*int(t>0),"ram":counts["ram"]*int(t>0)};tiers["disk"]=224-sum(tiers.values())
                require(row["sources"]==tiers and row["base"]==expected_step(idx,plan,slots,t>0))
                transferred=0 if m=="static" and t else 32*K*4096
                calls=32 if m=="scan" else (0 if not transferred else 32+int(np.count_nonzero(np.diff(np.sort(c[t].astype("i4"),axis=-1),axis=-1)!=1)))
                file=32*(14<<20) if m=="scan" else transferred
                require(row["pages"]==[file,transferred,calls])
            raw.setdefault((k,name),[]).append([row["ns"] for row in p["steps"]])
            if j:
                steps=p["steps"][4:];summary=clock_summary(raw[k,name])
                summary.update(file_per_step=steps[0]["base"][0]+steps[0]["pages"][0],
                    h2d_payload_per_step=steps[0]["base"][1]+steps[0]["pages"][1],sources=steps[0]["sources"],
                    rep_means_ms=np.array(raw[k,name])[:,4:].mean(1).tolist())
                summary["rep_means_ms"]=[v/1e6 for v in summary["rep_means_ms"]]
                summaries.setdefault(k,{})[name]=summary
    gates={};reuse={}
    for k,arms in summaries.items():
        hits=prior_step_hits(exact["dynamic-"+k][1])
        reuse[k]=dict(warm_repeats=hits[4:],pages_per_step=32*K,budgets={})
        extent=np.array([[extent_floor(layer) for layer in step]
                         for step in exact["dynamic-"+k][1][4:]]).sum(1)
        reuse[k]["mean_exact_extents_min_extents_and_pages_at_1p2"]=extent.mean(0).tolist()
        for b in ("small","large"):
            a=arms[b+"-sparse"]
            # Counterfactual only. Use exactly the base slots afforded to the
            # measured static 59 MiB cache; don't assign this traffic a latency.
            spill=arms[b+"-static"]["file_per_step"]-(a["file_per_step"]-32*K*4096)
            reuse[k]["budgets"][b]=dict(extra_base_file=spill,
                best_file_change=spill-32*K*4096,
                last_step_mean_file_change=spill-float(np.mean(hits[4:]))*4096)
            gates[k+"-"+b]={other:all(a[q]<(0.90 if other=="zero-sparse" else 1.)*arms[other][q]
                for q in ("mean_ms","p95_ms")) for other in ("zero-sparse",b+"-scan",b+"-static")}
    return dict(proof=proof,cells=summaries,gates=gates,reuse_diagnostic=reuse,peak_torch_reserved=reserved,
                all_correct=all(v["passed"] for v in proof.values()),all_speed=all(all(v.values()) for v in gates.values()))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("root","swap","anchor"):p.add_argument(k,type=Path)
    p.add_argument("pins",nargs=15);a=p.parse_args();print(json.dumps(audit(a.root,a.swap,a.anchor,a.pins),sort_keys=True,allow_nan=False))
