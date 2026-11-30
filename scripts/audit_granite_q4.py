"""Replay quality from target-level losses, or pressure clocks from private-inode receipts."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_rtn8 import GROUP_REPORT
from audit_granite_selected import REF,data
from granite_q4_control import Q4,Q6,EXE,TOOL,GGUF,INPUTS,RECORD
from granite_q4_period import SEAL,QUALITY,FIXED,BIN
from harpq.granite_gguf import compare_scores
from harpq.granite_pressure import admission_outcome,compare_panel,envelope,inspect_log,unit_oom,verify_q6_types
from harpq.integrity import sha256_file


def quality(root,*,recipe="q4",score_pin=QUALITY,fixed_pin=FIXED):
    require(recipe in ("q4","q6"),"unregistered recipe")
    model,seal_pin,payload,size=(Q4,SEAL,820105216,821840768) if recipe=="q4" else (
        Q6,"18a0b984d0923eb93e3f751c6590ec9b7fb36a68c6005af2230418b55e596bd3",1097469952,1099205504)
    seal=read(root/"identity/seal.json",seal_pin)
    require((seal["source"],seal["gguf"],seal["quantizer"],seal["tensors"],seal["payload"],seal["bytes"])==
            (GGUF,model,TOOL,242,payload,size),"model inventory")
    if recipe=="q6":verify_q6_types(seal["types"])
    pr=root.parent.parent;gr=pr.parent
    d=root/"quality";r=read(d/"result.json",score_pin)
    require((r["gpu"],r["inputs"],r["exe"],r["seal"],r["panels"])==(GPU,INPUTS,EXE,seal_pin,[DEV,GROUP_DEV]),"quality worker")
    b=read(gr/"original/result.json","b839755d5a4f3eb2cb74df042fb5cfee26c04a8ae449a961df0cc7af396d0aed")
    require(np.array_equal(np.reshape(b["ids"],(2,7)),INPUTS) and sha256_file(d/"fixed.bin")==r["fixed"]==fixed_pin,"history")
    fixed=compare_scores(data(gr/"original/logits.npy",b["logits"]),np.fromfile(d/"fixed.bin","<f4").reshape(14,49152))
    native_dir=pr/"route-deterministic-v2";b=read(native_dir/"result.json",REF)
    with data(native_dir/"bf16-repeat.npz",b["live_pins"]["bf16"]) as z:native_a=z["plain0"]
    native_dir=pr/"group-deterministic-v1";b=read(native_dir/"audit.json",GROUP_REPORT)
    native_dir=native_dir/"a/bf16";b=read(native_dir/"result.json",b["pins"][0])
    with data(native_dir/"quality.npz",b["quality"]) as z:native_b=z["loss"]
    panels={}
    for k,native,panel,pin,h in (("A",native_a,"dev",DEV,"db5e1c0957be15aac6cf34b4c188a60196ccd0a8dc639eaac46b48cf507ac0c6"),
                                  ("B",native_b,"group-dev",GROUP_DEV,"c6a2f41f0437a2eded4b987a1ff54c7362f0f1997c4c2579435a84a108353d57")):
        ids=np.array(read(pr/panel/"panel.json",pin)["rows"])
        f=d/(k+".bin");require(sha256_file(f)==r[k],"unsealed score")
        q=np.fromfile(f,RECORD).reshape(64,64)
        require(np.array_equal(q["target"],ids[:,1:]) and 0<=q["pred"].min()<=q["pred"].max()<49152 and
                np.isfinite(q["loss"]).all() and q["loss"].min()>=0,"bad scored targets")
        mix=pr/"rtn-mixed-v1"/("dynamic-"+k);m=read(mix/"result.json",h)
        with data(mix/"quality.npz",m["quality"]) as z:panels[k]=compare_panel(native,z["loss"],q["loss"],recipe)
    return dict(seal=seal_pin,quality=score_pin,panels=panels,fixed=fixed,equivalent=all(p["equivalent"] for p in panels.values()))


def clock(root,pins):
    seal=read(root/"identity/seal.json",SEAL);inodes=set();groups=set();runs=[]
    for i,p in enumerate(pins):
        d=root/f"p{i}";r=read(d/"period.json",p)
        c=read(d/"cold.json",r["cold"]);h,g=envelope(i,seal["payload"])
        require((c["period"],c["host"],c["gpu"],c["exe"],c["uuid"],c["model"],c["bytes"],c["resident"])==
                (i,h,g,BIN[g],GPU,Q4,seal["bytes"],0) and
                c["pages"]==(seal["bytes"]+c["pagesize"]-1)//c["pagesize"],"no cold admission")
        inodes.add((c["dev"],c["inode"]));groups.add(c["group"])
        log=d/"clock.log";require(sha256_file(log)==r["log"] and sha256_file(d/"fixed.bin")==r["fixed"],"unsealed raw observations")
        a,b=r["after"],c["before"];require(0<b["current"]<=h<<20 and 0<a["peak"]<=h<<20,"out of scope")
        stats=dict(period=i,host_mib=h,gpu_mib=g,host_peak=a["peak"],rc=r["rc"],
                   oom_kills=a["events"]["oom_kill"]-b["events"]["oom_kill"])
        if r["rc"]==0:
            lines=log.read_text();v=inspect_log(lines,g);require(r["measured"]==v and stats["oom_kills"]==0 and
                   r["fixed"]==FIXED and "offloaded 4/25 layers to GPU" in lines,"replay mismatch")
            stats.update({k:x for k,x in v.items() if k not in ("ns","read_bytes","major_faults")})
            stats["requests"]=[]
            for q in range(2):
                t=np.asarray(v["ns"])[:,q,4:]/1e6;rd=np.asarray(v["read_bytes"])[:,q,4:]
                stats["requests"].append(dict(mean_ms=float(t.mean()),p95_ms=float(np.quantile(t,.95)),n=t.size,
                       mean_read_bytes=float(rd.mean()),major_faults=int(np.asarray(v["major_faults"])[:,q,4:].sum())))
        else:require(stats["oom_kills"]>0 or "failed to allocate CUDA0 buffer" in log.read_text(),"unqualified failure")
        runs.append(stats)
    require(len(inodes)==len(groups)==len(pins)==4,"reused backing or scope")
    return dict(pins=pins,runs=runs)


def admission(root,pins):
    require(len(pins)==3,"three admission runs required")
    ref=read(root.parent.parent/"rtn-cache-v1/frequency4/result.json",
             "f221c3b31319dd45b100f64df872b88972c2281837177e31b18e2fd33ee916d1")
    floor=[ref["shared"]+w["payload"][0] for w in ref["witness"]]
    rows=[];inodes=set();groups=set()
    for i,p in enumerate(pins):
        d=root/"harp-admission"/f"a{i}";r=read(d/"admission.json",p);c=read(d/"cold.json",r["cold"])
        host=6144 if i==1 else 384
        require((c["host"],c["cap"],c["resident"],c["files"],c["pages"],c["shared"])==
                (host,320,0,9,62517,"d2fb9afff2369e5025a08f20307040a123310136e56cb188a53d4cfd8ed5b847"),"cold core")
        inodes.add(c["inode"]);groups.add(c["group"])
        log=d/"child.log";require(sha256_file(log)==r["log"],"worker log")
        markers=[l.split()[1] for l in log.read_text().splitlines() if l.startswith("HARP_STAGE ")]
        require(markers and markers==r["markers"],"worker milestone")
        if "unit" in r:
            require(unit_oom(c,r["unit"]) and r["outcome"]=="host_oom","no external OOM proof")
            peak=int(r["unit"]["MemoryPeak"]);gpeak=None
        else:
            child=json.loads((d/"child.json").read_text());w=json.loads((d/"device.json").read_text())
            require(child==r["worker"] and w["limit"]==320<<20 and w["probe_bytes"]==[1<<20,321<<20] and
                    w["free_before"]>3<<30 and r["outcome"]==admission_outcome(r["rc"],
                    r["after"]["events"]["oom_kill"]-c["before"]["events"]["oom_kill"],child["outcome"]) and
                    child["outcome"]=="torch_cuda_oom" and "320.00 MiB allowed" in child["error"] and
                    0<child["peak"]<=320<<20,"no real budgeted CUDA OOM")
            peak=r["after"]["peak"];gpeak=child["peak"]
        rows.append(dict(host=host,outcome=r["outcome"],host_peak=peak,cuda_peak=gpeak,last=markers[-1]))
    require(len(inodes)==len(groups)==3,"shared admission scope or file")
    return dict(runs=rows,pins=pins,minimum_live_device_bytes=floor)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("quality","quality-q6","clock","admission"))
    p.add_argument("root",type=Path);p.add_argument("pins",nargs="*")
    a=p.parse_args()
    if a.mode=="quality-q6":
        if len(a.pins)!=2:p.error("quality-q6 requires result and fixed-score SHA-256")
        r=quality(a.root,recipe="q6",score_pin=a.pins[0],fixed_pin=a.pins[1])
    elif a.mode=="quality":r=quality(a.root)
    else:r={"clock":clock,"admission":admission}[a.mode](a.root,a.pins)
    print(json.dumps(r,sort_keys=True,allow_nan=False))
