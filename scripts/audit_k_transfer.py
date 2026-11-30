"""Read-only replay: every warm transfer, GPU result, stream interval and paired wall clock."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from audit_original_k_requests import PRIMARY
from audit_k_fused import validate_step
from audit_k_tail import bounded, MANIFEST, GPU, need, verify_admission, sha256_file
from audit_anchor_wire import read_score_rows
from harpq.k_anchor import WIDTH
from harpq.k_requests import KERNEL
from harpq.k_transfer import overlap_ms,gains
from launch_k_requests import series


def host(s,g):
    return (s["limit"]==g*2**30 and 0<s["peak"]<=s["limit"] and s["swap"]==0 and
            not any(s["events"][k] for k in ("oom","oom_kill")))


def micro(path,old,index,g):
    r=json.loads(path.read_bytes());verify_admission(GPU,r["idle"])
    need((r["source"],r["gpu"],r["gib"],r["warmups"])==(PRIMARY,GPU,g,1) and host(r["scope"],g),"micro setup")
    shapes=[]
    for (n,_,_,h),source in zip(old["traffic"],old["sources"],strict=True):
        if source=="gpu":continue
        a,b=index[n]["shape"]
        sizes=tuple(a*b//256*w for w in WIDTH[index[n]["kind"]])
        need(sum(sizes)==h,"reference byte geometry")
        shapes.append(sizes)
    cap=max(map(sum,shapes));bill=sum(map(sum,shapes))
    need((r["bytes"],r["calls"],r["stages"],r["capacity"])==(bill,len(shapes),sum(map(len,shapes)),cap)
         and r["shape_counts"]==[[list(k),v] for k,v in sorted(Counter(shapes).items())],"wrong shapes")
    order=["pageable","serial","pair","ceiling"]
    need([k for k,_ in r["raw"]]==[k for j in range(4) for k in order[j:]+order[:j]] and
         all(type(v) is int and v>0 for _,v in r["raw"]),"wrong transfer timing order")
    return dict(digest=sha256_file(path),cap=cap,calls=len(shapes),stages=r["stages"],bill=bill,
                median_ms={k:float(np.median([v for m,v in r["raw"] if m==k])/1e6) for k in order})


def audit(root,prior,manifest,streams=None):
    prev=bounded(prior/"audit.json",PRIMARY);index=bounded(manifest,MANIFEST)["index"]
    if streams:
        first=bounded(root/"audit.json",streams)
        need(first["primary"]==PRIMARY and first["summary"]["4"]["passed"],"primary gate failed")
    summary={};cases={};tests={};groups=set();lines=[]
    for tag,row,h,g,arm in series(SimpleNamespace(transfer=not streams,streams=streams)):
        lines.extend(["START "+tag,"DONE "+tag])
        before=f"r{row}-{h}-{g}-ahead";ref=bounded(prior/"out"/before/"run.json",prev["cases"][before]["raw"])
        if g not in tests:tests[g]=micro(root/f"micro-{g}.json",ref["steps"][1],index,g)
        d=root/"out"/tag;r=json.loads((d/"run.json").read_bytes());verify_admission(GPU,r["idle"])
        need(all(r[k]==ref[k] for k in ("seal","cert","cal","gpu","mode","row","gib","history","stop","prompt",
                   "extra","empty","slots","aux","rows","storage","scores")),"changed scores, placement or coverage")
        need(r["pid"]>0 and r["setup_ns"]>0 and r["scope"].endswith(".scope") and r["scope"] not in groups,"scope reused")
        groups.add(r["scope"])
        mat=read_score_rows(d/"scores.npy",ref["scores"],32)
        need(mat.shape==(8,32000) and len(r["steps"])==8 and mat.argmax(1).tolist()==[t["token"] for t in r["steps"]],
             "incomplete emission")
        env=[r["initial"],*(t["scope"] for t in r["steps"])]
        need(all(host(s,g) for s in env),"host envelope breach")
        tm=[];bills=[];profile=[]
        for i,(t,old) in enumerate(zip(r["steps"],ref["steps"],strict=True)):
            bills.append(validate_step(t,old,"fused",i==0,KERNEL));tm.append(t["ns"]/1e6)
            sc=t["scope"]
            if arm=="ahead":
                need("transfer" not in sc,"unexpected staging")
                continue
            tr=sc["transfer"];names=[v[0] for v in old["traffic"] if v[3]] if i else []
            need(tr["uploads"]==names and tr["slot_bytes"]==(tests[g]["cap"] if i else 0),"unbound transfers")
            same=arm in ("same","same-time")
            need(tr.get("shared_stream",False)==same,"wrong CUDA stream arm")
            if arm in ("pair","same"):
                need(set(tr)==({"uploads","slot_bytes"}|({"shared_stream"} if same else set())),"timing arm instrumented")
            else:
                cp,k=tr["copy"],tr["gemv"];need(len(cp)==len(names) and len(k)==(224 if i else 0),"event coverage")
                ov=overlap_ms(cp,k)
                if i:
                    durations=[sum(b-a for a,b in stream) for stream in (cp,k)]
                    need(0<=ov<=min(durations)+1e-5 and max(durations)<tm[-1],"bad GPU timeline")
                    if same:need(ov==0,"same-stream copy overlapped its kernels")
                    profile.append([*durations,ov])
        cases[tag]=dict(raw=sha256_file(d/"run.json"),first_ms=tm[0],warm_ms=tm[1:],io=bills,
                        peak=env[-1]["peak"],max_events=env[-1]["events"]["max"],
                        torch_alloc_peak=r["final"][1],torch_reserved_peak=r["final"][3],profile=profile)
    need((root/("streams.log" if streams else "pairs.log")).read_text().splitlines()==lines,"incomplete series")
    for g in ((4,) if streams else (2,4)):
        def runs(arm):
            label="s" if streams else "p"
            return [cases[f"{label}{rep}-r{row}-{h}-{g}-{arm}"] for rep in (0,1) for row,h in ((0,"common"),(2,"own"))]
        a,b=runs("same" if streams else "ahead"),runs("pair")
        result=gains([v["warm_ms"] for v in a],[v["warm_ms"] for v in b],.05 if streams else .10)
        result.update(first_ms=[float(np.mean([v["first_ms"] for v in group])) for group in (a,b)],
                      peak=[max(v["peak"] for v in group) for group in (a,b)],
                      device_peak=[max(v["torch_alloc_peak"] for v in group) for group in (a,b)],
                      profile_mean=np.mean(cases["profile-same-4" if streams else f"profile-{g}"]["profile"],axis=0).tolist(),
                      max_other_warm_read=max(bill[2] for v in a+b for bill in v["io"][1:]))
        summary[g]=result
    return dict(primary=PRIMARY,cases=cases,micro=tests,summary=summary,external_speed=False,
                **({"streams_parent":streams} if streams else {}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for s in ("root","prior","manifest"):p.add_argument(s,type=Path)
    p.add_argument("--streams")
    a=p.parse_args();print(json.dumps(audit(a.root,a.prior,a.manifest,a.streams),sort_keys=True,allow_nan=False))
