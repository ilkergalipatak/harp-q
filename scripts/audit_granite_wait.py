"""Audit direct-read spans against native intact routing, transfer and CUDA receipts."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_gap import intact_gate, worker
from audit_marian_bands import require
from granite_native_period import digest
from harpq.granite_extent import span

DEADLINE=451380519


def possible_rescue(step,file_ns,deadline):
    return step>deadline>=step-file_ns


def position(q,t,calls,events,step):
    require(len(calls)==len(events)==4,"four W8-bearing reads required")
    sums=dict(file_ns=0,pread_ns=0,idle_pure_ns=0,pure_calls=0,idle_pure_calls=0,
              idle_at_entry=0,pending_both_calls=0,became_ready_calls=0,
              idle_mixed_ns=0,pure_ns=0,step_ns=step)
    last=0
    for (e,p,prior),event in zip(calls,events,strict=True):
        off,n,_,_=span(("input","output")[p],prior,4)
        require(event[:8]==[q,t,23,e,p,3 if prior else 0,off,n],"wrong expert/extent")
        b4,after,a,b,c,d=event[8:]
        require(a>0 and last<=a,"reads overlap")
        require(b4 in (0,1) and after in (0,1) and not (b4 and not after)
                and a<=b<c<=d,"impossible stream/clock")
        last=d
        sums["file_ns"]+=d-a;sums["pread_ns"]+=c-b
        sums["pure_calls"]+=bool(prior);sums["idle_at_entry"]+=b4
        sums["pending_both_calls"]+=not after
        sums["became_ready_calls"]+=not b4 and bool(after)
        sums["idle_pure_calls"]+=bool(prior and b4)
        if prior:sums["pure_ns"]+=d-a
        if b4:sums["idle_pure_ns" if prior else "idle_mixed_ns"]+=d-a
    require(sums["file_ns"]<=step,"file spans exceed measured token duration")
    return sums


def pair_result(study,old,slots,exe,pair):
    d=study/f"pair{pair}" if pair else study
    intact_gate(d,old,pair)
    w=worker(d,old,"intact",slots,exe,pair)
    require(w["supervisor"]=="51b531a0f36862d48af9788ab20d9a7dbcb27ef4d65a171977158ccf3094d647","wrong supervisor")
    lines=(d/"intact/native.log").read_text().splitlines()
    def events(tag):
        return [list(map(int,line.split()[1:])) for line in lines if line.startswith(tag+" ")]
    wait=events("GNWAIT");steps=events("GNCACHE")
    require(len(wait)==128 and len(steps)==64,"incomplete step stream")
    require(all(x[-1]<=y[-4] for x,y in zip(wait,wait[1:])),"cross-step clock overlap")
    rows=[]
    for q in range(2):
        for t in range(16,32):
            off=4*(q*16+t-16)
            io=w["tr"][q,t,23].reshape(16,8)
            calls=[(int(row[1]),int(row[2]),int(row[7])) for row in io if row[3]==4]
            row=position(q,t,calls,wait[off:off+4],steps[q*32+t][-1])
            rows.append(dict(prompt=pair*2+q,pos=t,**row))
    return dict(rows=rows,period=w["period"],peak=w["peak"],host_peak=w["host_peak"],
                boot=w["boot"],group=w["group"],interval=w["time"])


def summarize(rows):
    prompts=sorted({r["prompt"] for r in rows})
    ratios=[];lower=[]
    for q in prompts:
        seq=[r for r in rows if r["prompt"]==q]
        require([r["pos"] for r in seq]==list(range(16,32)),"missing decode step")
        selected=seq[1:3];ns=sum(r["step_ns"] for r in selected)
        ratios.append(sum(r["file_ns"] for r in selected)/ns)
        lower.append(sum(r["idle_pure_ns"] for r in selected)/ns)
    totals={k:sum(r[k] for r in rows) for k in rows[0] if k not in ("prompt","pos")}
    return dict(gap_file_fractions=ratios,gap_idle_pure_fractions=lower,
                gap_median=float(np.median(ratios)),gap_max=max(ratios),
                totals=totals,deadline_misses=sum(r["step_ns"]>DEADLINE for r in rows),
                possible_rescues=sum(possible_rescue(r["step_ns"],r["file_ns"],DEADLINE) for r in rows))


def audit(study,old,slot_path,exe,*,pilot=False):
    require(digest(slot_path)=="a9d97b6d478887148fd49f6c279df4dd9cd2b216b4c4e972680b0f427a39e7ae","wrong slots")
    pairs=[pair_result(study,old,slot_path.read_bytes(),exe,i) for i in range(1 if pilot else 8)]
    require(len({p["group"] for p in pairs})==len(pairs) and len({p["boot"] for p in pairs})==1
            and all(a["interval"][1]<=b["interval"][0] for a,b in zip(pairs,pairs[1:])),"overlap or reboot")
    r=dict(schema="granite-terminal-wait-v1",exe=exe,deadline_ns=DEADLINE,pairs=pairs,pilot=summarize(pairs[0]["rows"]))
    if not pilot:r["replication"]=summarize([row for p in pairs[1:] for row in p["rows"]])
    return r


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("study","old","slots"):p.add_argument(name,type=Path)
    p.add_argument("exe_sha");p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    print(json.dumps(audit(a.study,a.old,a.slots,a.exe_sha,pilot=a.pilot),sort_keys=True,allow_nan=False))
