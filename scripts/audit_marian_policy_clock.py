"""Replay the wide-vs-folded policy clock against each policy's own qualification."""
import argparse
import json
from pathlib import Path

from audit_marian_bands import read, require
from audit_marian_clock import ARMS, DOCS, check_entry, ledger, parts, unique_periods
from harpq.marian_cache_clock import policy_cost, policy_schedule

EVIDENCE=Path(__file__).resolve().parents[1]/"docs"/"evidence"
QUALIFIED={"wide":("cache-v1","marian-cache.sha256"),
           "folded":("static-physical-v1","marian-static-physical.sha256")}


def qualify_clock(m,ref,i):
    cell,_=policy_schedule(i)
    same=("arm","teacher","streamed","view","panel","core","cal","gpu","torch",
          "cache","retained_gpu_host_bytes")
    require(all(m[k]==ref[k] for k in same) and m["cache"]==cell and m["policy_period"]==i
            and m["clock_period"] is None,"changed worker or schedule")
    for k in ("static_control","fixed","admission"):
        require((k in m)==(k in ref) and m.get(k)==ref.get(k),"changed static admission")
    ev=dict(line.split() for line in m["events"].splitlines())
    require(m["host_cap"]==4<<30 and m["swap"]==0 and 0<m["peak"]<=4<<30
            and m["torch_peak"]>0 and ev["oom"]==ev["oom_kill"]=="0","unqualified scope")
    lo,hi=m["clock_window"];start,ready=m["setup_window"]
    require(all(type(t) is int for t in (start,ready,lo,hi)) and 0<start<ready<=lo<hi,"setup overlaps score")
    scope=m["group"],start,hi
    unique_periods([scope])
    return scope


def period(study,d,arm,i,pin):
    cell,reverse=policy_schedule(i);prior,source=QUALIFIED[cell]
    rel=f"{cell}/{arm}/manifest.json"
    path=study/prior/rel
    ref=read(path,ledger(EVIDENCE/source)[rel]);rows=list(parts(path.parent,ref))
    folder=d/arm/f"p{i}"
    m=read(folder/"manifest.json",pin)
    scope=qualify_clock(m,ref,i)
    prev,stop=m["clock_window"];clocks=[]
    for want,got,scored in ((rows[:2],m["warmups"],False),
                            (rows[::-1] if reverse else rows,parts(folder,m),True)):
        for old,new in zip(want,got,strict=True):
            c=check_entry(old,new,prev,stop);prev=new["clock"]["end"]
            if scored:clocks.append(c)
    if reverse:clocks.reverse()
    bill=[sum(row.get("file_h2d",[0,0])[j] for row in rows) for j in range(2)]
    meta=dict(policy=cell,steps=sum(len(row["ids"]) for row in rows),file_h2d=bill,
              setup_ms=(m["setup_window"][1]-scope[1])/1e6,
              torch_peak=m["torch_peak"],host_peak=m["peak"],retained=m["retained_gpu_host_bytes"])
    return scope,clocks,meta


def report(study,d,pins):
    require(set(pins)=={f"{a}/p{i}/manifest.json" for a in ARMS for i in range(4)},
            "eight distinct clock receipts required")
    docs=read(study/"free-v1/score-v1/witness.json",DOCS)["docs"]
    require(len(docs)==256 and len(set(docs))==170,"wrong WMT documents")
    scopes=[];periods={};metrics={}
    for a in ARMS:
        grouped={"wide":[],"folded":[]}
        for i in range(4):
            key=f"{a}/p{i}";s,c,m=period(study,d,a,i,pins[key+"/manifest.json"])
            scopes.append(s);grouped[m["policy"]].append(c);periods[key]=m
        metrics[a]=policy_cost(grouped["folded"],grouped["wide"],docs,teacher=a=="teacher-stream")
    return dict(scopes=unique_periods(scopes),documents=len(set(docs)),segments=len(docs),
                periods=periods,endpoints=metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path);p.add_argument("archive",type=Path);p.add_argument("receipts",type=Path)
    a=p.parse_args()
    print(json.dumps(report(a.study,a.archive,ledger(a.receipts)),sort_keys=True,allow_nan=False))
