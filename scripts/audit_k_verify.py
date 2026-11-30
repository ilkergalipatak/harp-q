"""Replay each full-model compute path, packet witness and exclusive clock without a GPU."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit_k_aux_memory import MANIFEST
from audit_k_fused import bounded,npfile,need,verify_admission,GPU,validate_step,sha256_file
from audit_k_fused_long import HOST
from harpq.k_verify_clock import partition
from launch_k_verify import jobs

PRIMARY="5eb7d1686a1279494ccee648843bf400b7d7e297d991b93accb773a044ac91fe"


def audit(mode,root,cache,prior,manifest,pairs_sha=None):
    old=bounded(prior/"audit.json",PRIMARY)
    hosts=bounded(cache/"host-audit.json",HOST)
    index=bounded(manifest,MANIFEST)["index"]
    kernel=old["kernel"];events=[];cases={};groups=set();clocks={}
    control=None
    if mode=="overlap":
        gate=bounded(root/"pairs.json",pairs_sha)
        need(gate["host_strict"] and gate["warm_io_exact"] and len(gate["cases"])==16 and gate["kernel"]==kernel,
             "unproven overlap prerequisite")
        control="chunks" if gate["passed"] else "serial"
    for key,g,row,arm in jobs(mode,control):
        events.extend(["START "+key,"DONE "+key])
        p=root/"out"/key;r=json.loads((p/"run.json").read_bytes())
        verify_admission(GPU,r["idle"])
        base=bounded(cache/f"host-{g}-p{row}"/"run.json",hosts["cases"][f"{g}-{row}"]["raw"])
        ref=f"r0-g{g}-p{row}-xfused"
        f=bounded(prior/"out"/ref/"run.json",old["cases"][ref]["raw"])
        need(all(r[k]==base[k] for k in ("mode","seal","cert","gpu","cal","gib","row","extra",
                                         "empty","slots","storage","aux","rows")),"different cache or inputs")
        need(r["scores"]==f["scores"] and r["scope"] not in groups and r["scope"].endswith(".scope")
             and r["pid"]>0 and r["setup_ns"]>0 and len(r["steps"])==4,"fresh complete request or scores")
        groups.add(r["scope"]);scores=npfile(p/"scores.npy",r["scores"])
        no_slots=[n for n,*_ in base["steps"][0]["traffic"] if n not in base["slots"]]
        stages=[size for n in no_slots for size in index[n]["size"]]
        witness_bytes=sum(32*((s+(1<<20)-1)//(1<<20)) for s in stages)
        rows=[];times=[];bills=[]
        for i,(s,b) in enumerate(zip(r["steps"],base["steps"],strict=True)):
            bill=validate_step(s,b,"fused",i==0,kernel);bills.append(bill)
            t=s["scope"];need(t["arm"]==arm and int(scores[i].argmax())==s["token"],"wrong result or arm")
            if arm=="profile":
                vals=partition(s["ns"],t["clocks"])
                need(all(vals[n]>0 if bill[0] else vals[n]==0 for n in
                         ("read","crc","inner_sha_header","frame_sha","body_other")) and
                     vals["h2d"]>0 and vals["host"]>0 and (vals["project"]>0)==(i>0),"invalid attribution")
                rows.append(vals)
            else:need("clocks" not in t,"instrumentation in paired clocks")
            hashes=arm=="chunks" or (arm=="ahead" and control=="chunks")
            if hashes:
                need(t["verify"]==dict(admitted=len(stages),digest_bytes=witness_bytes,checked=i*len(stages),
                                       checked_bytes=i*sum(stages)),"missed or unbound chunk verification")
            else:need("verify" not in t,"unauthorized repeat verifier")
            if arm=="ahead":
                trace=t["ahead"];names=no_slots if i else []
                need(trace["names"]==names and trace["jobs"]==len(names)
                     and 0<=trace["hidden_ns"]<=trace["work_ns"]<=s["ns"]
                     and 0<=trace["wait_ns"]<=s["ns"],"incorrect or unbounded lookahead")
                sizes={n:c for n,_,_,c in base["steps"][0]["traffic"]}
                need(trace["peak_bundle"]==max((sizes[n] for n in names),default=0) and
                     (trace["work_ns"]>0)==bool(names) and (not names)==(trace["wait_ns"]==0),
                     "unexpected prefetched payload/clock")
            times.append(s["ns"]/1e6)
        env=[r["initial"],*(s["scope"] for s in r["steps"])]
        need(all(t["limit"]==g*2**30 and t["swap"]==0 and not t["events"]["oom"] and
                 not t["events"]["oom_kill"] for t in env),"cgroup constraint or OOM")
        cases[key]=dict(raw=sha256_file(p/"run.json"),first_ms=times[0],warm_ms=times[1:],bill=bills,
                        peak=max(t["peak"] for t in env),limit_events=env[-1]["events"]["max"],
                        within_limit=all(t["peak"]<=t["limit"] for t in env),digest_bytes=witness_bytes if hashes else 0)
        if arm=="ahead":
            steps=[s["scope"]["ahead"] for s in r["steps"][1:]]
            cases[key]["look"]={n:sum(t[n] for t in steps)/3 for n in
                                 ("jobs","work_ns","hidden_ns","wait_ns","peak_bundle")}
        if rows:
            clocks[g]={k:sum(s[k] for s in rows[1:])/3e6 for k in rows[0]}
    need((root/(mode+".log")).read_text().splitlines()==events,"incomplete or reordered schedule")
    exact=all(not any(s[2] for s in v["bill"][1:]) for v in cases.values())
    memory=all(v["within_limit"] for v in cases.values())
    if mode=="profile":
        z=clocks[2];share=(z["inner_sha_header"]+z["frame_sha"])/sum(z.values())
        return dict(cases=cases,warm_ms=clocks,hash_share=share,try_chunks=share>=.25 and exact and memory,kernel=kernel)
    out={}
    overlap=mode=="overlap"
    left,right=(control,"ahead") if overlap else ("serial","chunks")
    for g in ((2,) if overlap else (2,4)):
        stats={};pairs=[]
        for arm in (left,right):
            rr=[cases[("look-" if overlap else "")+f"r{rep}-g{g}-p{row}-{arm}"] for rep in (0,1) for row in (0,1)]
            warm=np.array([x["warm_ms"] for x in rr]).ravel()
            stats[arm]=dict(first_ms=float(np.mean([x["first_ms"] for x in rr])),mean_ms=float(warm.mean()),
                            p50_ms=float(np.median(warm)),p95_ms=float(np.quantile(warm,.95)))
        for rep in (0,1):
            for row in (0,1):
                prefix=("look-" if overlap else "")+f"r{rep}-g{g}-p{row}-"
                pairs.append(1-sum(cases[prefix+right]["warm_ms"])/sum(cases[prefix+left]["warm_ms"]))
        a,b=stats[left],stats[right]
        gain=1-b["mean_ms"]/a["mean_ms"];cold=b["first_ms"]/a["first_ms"]-1
        out[g]=dict(**stats,pairs=pairs,gain=gain,cold_change=cold,
                    passed=(cold<=.05 and min(pairs)>0 and gain>=.05) if overlap else
                           cold<=.10 and ((min(pairs)>0 and gain>=.10) if g==2 else gain>=-.05))
    obj=dict(cases=cases,summary=out,passed=exact and memory and all(s["passed"] for s in out.values()),
                warm_io_exact=exact,host_strict=memory,kernel=kernel,total_vram_gate=False)
    if overlap:obj.update(control=control,primary=pairs_sha)
    return obj


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("profile","pairs","overlap"))
    for n in ("root","cache","prior","manifest"):p.add_argument(n,type=Path)
    p.add_argument("--pairs-sha")
    a=p.parse_args();print(json.dumps(audit(a.mode,a.root,a.cache,a.prior,a.manifest,a.pairs_sha),sort_keys=True,allow_nan=False))
