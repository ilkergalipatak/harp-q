"""Replay full-panel timed periods against immutable, independently qualified physical outputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_marian_bands import GPU, SEAL, read, require
from harpq.integrity import sha256_file
from harpq.marian_cache_clock import compare, order, validate_sample, visits
from marian_cache_forecast import PANEL, PINS, STEPS

CACHE_LEDGER="1c3a385291813a6599b6baf488d1adeae882432d4d5c0f407222e1547ac57e16"
CACHE_RESULT="47a51184703e71b5fd8c75a8e56485cc190c4ef0c97e16ca917eec470db296fb"
DOCS="79e3bcb1f65c943cb790b9b2e5e87781787edf33bcb8330796a27ef4cfe2e3ae"
ARMS=("stream","teacher-stream")


def ledger(path):
    entries=[line.split() for line in path.read_text().splitlines()]
    out={p:h for h,p in entries}
    require(len(out)==len(entries),"duplicate path")
    return out


def parts(d,m):
    for n,p in zip(range(16,257,16),m["parts"],strict=True):
        block=read(d/f"part-{n:03}.json",p)
        require(len(block)==16,"truncated part")
        yield from block


def check_entry(ref,row,earliest,stop):
    c=row["clock"]
    require({k:v for k,v in row.items() if k!="clock"}==ref,"changed physical output or I/O receipt")
    if "loss" in ref:
        require(np.asarray(ref["loss"],"<f8").tobytes()==np.asarray(row["loss"],"<f8").tobytes(),
                "changed teacher-loss bits")
    require(earliest<=c["begin"]<c["end"]<=stop,"overlapping or out-of-period sentence")
    return validate_sample(c,len(ref["ids"]))


def unique_periods(scopes):
    end=0;groups=set()
    for g,lo,hi in scopes:
        require(g.startswith("run-") and g not in groups and 0<lo<hi and end<=lo,"reused or overlapping scope")
        groups.add(g);end=hi
    return len(groups)


def period(study,d,arm,i,pin):
    cell=order(i);prior=study/"cache-v1";orig=study/"free-v1"
    require(sha256_file(prior/"receipts.sha256")==CACHE_LEDGER,"unsealed cached source ledger")
    admitted=read(prior/"result.json",CACHE_RESULT)
    bd=orig/arm if cell=="zero" else prior/cell/arm
    refpin=PINS[arm] if cell=="zero" else ledger(prior/"receipts.sha256")[f"{cell}/{arm}/manifest.json"]
    ref=read(bd/"manifest.json",refpin);base=list(parts(bd,ref))
    folder=d/arm/f"p{i}";m=read(folder/"manifest.json",pin)
    require(all(m[k]==ref[k] for k in ("arm","view","panel","core","cal","torch","gpu","teacher","streamed"))
            and (m["gpu"],m["core"],m["panel"],m["arm"],m["clock_period"],m["cache"])==
            (GPU,SEAL,PANEL,arm,i,cell),"different worker, inputs or schedule")
    retained=[0,0] if cell=="zero" else admitted["cells"][f"{cell}/{arm}"]["retained_gpu_host_bytes"]
    events=dict(line.split() for line in m["events"].splitlines())
    require(m["retained_gpu_host_bytes"]==retained and m["host_cap"]==4<<30 and m["swap"]==0
            and events["oom"]==events["oom_kill"]=="0" and 0<m["peak"]<=4<<30 and m["torch_peak"]>0,
            "resource envelope or residency changed")
    lo,hi=m["clock_window"];prev=lo
    warm,measured=visits(base,i);clocks=[]
    for refs,actual,scored in ((warm,m["warmups"],False),(measured,parts(folder,m),True)):
        for old,new in zip(refs,actual,strict=True):
            sample=check_entry(old,new,prev,hi);prev=new["clock"]["end"]
            if scored:clocks.append(sample)
    if i//3==1:clocks.reverse()
    scope=m["group"],lo,hi
    require(unique_periods([scope])==1 and len(clocks)==256
            and sum(len(c[2])+1 for c in clocks)==STEPS[arm],"wrong population")
    return scope,clocks


def report(study,d,path):
    pins=ledger(path)
    require(set(pins)=={f"{a}/p{i}/manifest.json" for a in ARMS for i in range(9)},"incomplete clock ledger")
    docs=read(study/"free-v1/score-v1/witness.json",DOCS)["docs"]
    require(len(docs)==256 and len(set(docs))==170,"wrong WMT document panel")
    scopes=[];results={}
    for a in ARMS:
        runs={c:[] for c in ("zero","narrow","wide")}
        for i in range(9):
            scope,samples=period(study,d,a,i,pins[f"{a}/p{i}/manifest.json"])
            scopes.append(scope);runs[order(i)].append(samples)
        for c in ("narrow","wide"):
            results[f"{a}/{c}"]=compare(runs["zero"],runs[c],docs)
    return dict(scopes=unique_periods(scopes),panel=PANEL,admission=CACHE_RESULT,
                cells=results,joint_pass=all(v["pass"] for v in results.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("clock",type=Path)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ledger",type=Path);mode.add_argument("--period",nargs=3,metavar=("ARM","INDEX","SHA"))
    a=p.parse_args()
    if a.ledger:print(json.dumps(report(a.study,a.clock,a.ledger),sort_keys=True,allow_nan=False))
    else:
        arm,i,pin=a.period
        if arm not in ARMS:raise ValueError("unknown arm")
        period(a.study,a.clock,arm,int(i),pin)
        print("Qualified:",arm,i,pin,flush=True)
