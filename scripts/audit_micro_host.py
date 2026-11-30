"""Host admission, *not* latency comparison. Rebuild slots and every requested byte."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import numpy as np
from audit_qcompact import FIT,GPU,LIB,MANIFEST,MAP,PKG,archive,compare_outputs,read,require,verify_admission
from audit_qscan import LIB as QUEUE
from audit_qsmall import ORACLE
from harpq.anchor_residency import choose_slots,expected_step
from harpq.qlang import depth
from harpq.qscan import check_queue
from harpq.qsmall import admission_limits,admission_periods,verify_scope

OLD="40e88863a0e667eb27ad5723ea42fbb82cb7f9c0398603bb5feba01a3e7d65a1"

def audit(d,old,oracle,anchor,swap,ledger):
    pairs=[s.split() for s in ledger.read_text().splitlines()]
    pins={p:h for h,p in pairs}
    require(len(pins)==len(pairs))
    idx=read(anchor/"packs/manifest.json",MANIFEST)["matrices"].copy()
    idx.update(read(swap/"grouped/result.json",PKG)["matrices"])
    require(len(idx)==224)
    plan={n:2 if n.endswith(".up_proj") else 4 if n.endswith(".down_proj") and
          int(n.split(".")[2]) in (1,24,29,30) else depth(n,"full") for n in idx}
    ref=read(old/"result.json",OLD);dense=read(oracle/"result.json",ORACLE)
    seen=set();previous=0;periods={};used=set()
    for gib,rep in admission_periods():
        tag=f"g{gib}-r{rep}-eight-exact";path=d/tag
        def receipt(name):
            key=f"{tag}/{name}.json";used.add(key)
            return read(path/(name+".json"),pins[key])
        if not all(f"{tag}/scope-{s}.json" in pins for s in ("start","end")):
            periods[tag]=dict(status="unwitnessed");used.update(k for k in pins if k.startswith(tag+"/"));continue
        start,end=receipt("scope-start"),receipt("scope-end")
        status=verify_scope(start,end,gib,previous,seen);seen.add(end["scope"]);previous=end["end"]
        out=periods[tag]=dict(status=status,scope=end["scope"],host_cap=end["cap"],host_peak=end["peak"],
                              rc=end["rc"],oom_kill=end["events"]["oom_kill"])
        if status!="finished":continue
        r=receipt("result");verify_admission(GPU,r["idle"])
        require(all(r[k]==ref[k] for k in ("gpu","manifest","package","probe","map","kernel","mode","budget",
            "shared_gpu","static_gpu","index","placement","gpu_allocator_cap","host_kernel","host_study",
            "threads","leaf_queue_kernel","up_band_pages")))
        require((r["manifest"],r["package"],r["probe"],r["map"],r["kernel"],r["leaf_queue_kernel"])==
                (MANIFEST,PKG,FIT,MAP,LIB,QUEUE))
        gpu,ram,cap=admission_limits(gib);slots=choose_slots(idx,plan,gpu,ram)
        require(r["rep"]==rep and r["host_admission"]==dict(gib=gib,scope=end["scope"],total_gpu_cap_verified=False)
                and r["host_cap"]==end["cap"] and r["swap_cap"]==0 and
                r["memory_events"]["oom"]==r["memory_events"]["oom_kill"]==0 and
                0<r["host_peak"]<=end["peak"]<=gib<<30 and
                0<r["gpu_allocated_peak"]<=r["peak_reserved"]<=r["gpu_allocator_cap"]==cap)
        require(r["pool"]=={tier:sum(size for t,_,size in slots.values() if t==tier) for tier in ("gpu","ram")})
        out.update(pool=r["pool"],torch_reserved_peak=r["peak_reserved"],panels={})
        for key in ("wiki","play"):
            p=r["panels"][key];baseline=ref["panels"][key]
            x,c=archive(path/(key+".npz"),p["archive"]);a,b=archive(old/(key+".npz"),baseline["archive"])
            require(np.array_equal(x.view("u4"),a.view("u4")) and np.array_equal(c,b))
            proof=compare_outputs(x,c,archive(oracle/(key+".npz"),dense["archives"][key]))
            require(proof["passed"] and len(p["steps"])==12)
            charged=[];guest=[]
            for t,(s,o) in enumerate(zip(p["steps"],baseline["steps"],strict=True)):
                hits=Counter(slots[n][0] if t and n in slots else "disk" for n in idx)
                base=expected_step(idx,plan,slots,t>0)
                require(s["sources"]=={k:hits[k] for k in ("disk","ram","gpu")} and s["base"]==base and
                    s["embedding"]==[8192,8192] and s["input"]==o["input"] and s["next"]==o["next"]==int(x[t].argmax())
                    and check_queue(c[t],s["leaf_queue"])==s["pages"] and s["pages"][:2]==[59<<20]*2
                    and type(s["guest_read_bytes"]) is int and s["guest_read_bytes"]>=0)
                charged.append([b+(59<<20)+8192 for b in base]);guest.append(s["guest_read_bytes"])
            require(all(v==charged[1] for v in charged[1:]))
            out["panels"][key]=dict(proof=proof,cold_file_h2d=charged[0],warm_file_h2d=charged[1],
                                    warm_sources=p["steps"][1]["sources"],guest_read_bytes=guest)
    require(used==set(pins))
    return dict(periods=periods,admitted={g:all(periods[f"g{g}-r{j}-eight-exact"]["status"]=="finished"
                for j in (0,1)) for g in (2,4)},external_latency=False,total_gpu_cap_verified=False)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("study","old","oracle","anchor","swap","ledger"):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(audit(a.study,a.old,a.oracle,a.anchor,a.swap,a.ledger),sort_keys=True,allow_nan=False))
