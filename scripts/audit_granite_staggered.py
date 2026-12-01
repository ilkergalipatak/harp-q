"""Audit the event-triggered pilot against both independent decoder and byte forecast."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_live_ready import ledger,observe,read,require
from harpq.granite_live_ready import arrival_latencies,clock_job
from run_granite_live_ready import digest,read_qualified

FORECAST="45dbc6f834b5492548827b07e02339e418c2634b2fe910e1b4331ed71c9b6fb7"
BIN={"tight":"571a3a11ec5a8e1e34d6f6c5458c3220bd8c8648969b6af456468afa946f1b1b",
     "wide":"f00b063b195955dd29a59dec7dc894e09fecc418ef28b98e5f4cb3d0d6a03860"}
ARMS=("serial","staggered")

def collect(study,pin,timed):
    f=study/("clock.sha256" if timed else "receipts.sha256");require(digest(f)==pin,"changed ledger")
    forecast=read(study/"forecast-pass.json",FORECAST);require(forecast["admit"],"screen failed")
    seals=ledger(f);workers={};alltags=set()
    for b,exe in BIN.items():
        jobs=([(i,*clock_job(b,i,staggered=True)) for i in range(4)] if timed else
              [(None,arm,False) for arm in ARMS])
        for i,arm,rev in jobs:
            tag=f"{b}/p{i}-{arm}" if timed else f"{b}/{arm}"
            alltags.update([tag+"/scope.json",tag+"-admission.json"])
            v=observe(study,b,arm,seals,i,staggered=True)
            expected=forecast["budgets"][b]["pairs"]["0"][int(rev)][arm]
            require(v["exe"]==exe and v["reads_file_h2d_guest"][1:3]==expected[:2],"binary or bill differs")
            workers[tag]=v
    require(set(seals)==alltags,"wrong roster")
    return workers

def chronology(rows):
    seq=list(rows);require(len({r["group"] for r in seq})==len(seq),"reused process scope")
    require(all(x["interval"][1]<=y["interval"][0] for x,y in zip(seq,seq[1:])),"out of order or overlapping")

def qualify(study,pin):
    workers=collect(study,pin,False);chronology(workers.values())
    return dict(ledger=pin,forecast=FORECAST,exact=True,workers=workers)

def report(study,qpin,cpin):
    q=read_qualified(study,qpin,qualify);w=collect(study,cpin,True);budgets={}
    chronology([q["workers"][f"{b}/{a}"] for b in BIN for a in ARMS]+list(w.values()))
    for b in BIN:
        orders=[{},{}];s={}
        for i in range(4):
            arm,rev=clock_job(b,i,staggered=True);v=w[f"{b}/p{i}-{arm}"]
            emitted=q["workers"][f"{b}/{arm}"]["emitted"]
            require(v["emitted"]==(emitted[::-1] if rev else emitted),"length changed")
            t=v["timing"];lat=arrival_latencies(t["ttft_ns"],t["completion_ns"])
            orders[int(rev)][arm]=dict(n=sum(v["emitted"]),end=t["makespan_ns"],itl=t["itl_ns"],
                                       bill=v["reads_file_h2d_guest"][1:3],**lat)
        for a in ARMS:
            x=[o[a] for o in orders];itl=[n for v in x for lane in v["itl"] for n in lane]
            s[a]=dict(token_s=1e9*sum(v["n"] for v in x)/sum(v["end"] for v in x),
                      mean_itl_ms=float(np.mean(itl))/1e6,p95_itl_ms=float(np.quantile(itl,.95))/1e6,
                      file_h2d_by_order=[v["bill"] for v in x],
                      **{k[:-3]+"_s":(np.mean([v[k] for v in x],axis=0)/1e9).tolist()
                         for k in ("ttft_ns","completion_ns")})
        ratios=[o["serial"]["end"]/o["staggered"]["end"] for o in orders]
        budgets[b]=dict(arms=s,order_ratios=ratios,throughput_ratio=s["staggered"]["token_s"]/s["serial"]["token_s"])
    return dict(qualification=qpin,clock=cpin,workers=w,budgets=budgets,external_claim=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    p.add_argument("pin");p.add_argument("--clock")
    a=p.parse_args();out=report(a.study,a.pin,a.clock) if a.clock else qualify(a.study,a.pin)
    print(json.dumps(out,sort_keys=True,allow_nan=False))
