"""Sensitivity only: complete forward-order serial and paired periods before reboot."""
import argparse
import json
from pathlib import Path
from audit_granite_live_ready import ledger,observe,read,require
from audit_granite_seven import jobs,tag
from run_granite_live_ready import digest

def aggregate(obs):
    if set(obs)!={(h,a) for h in range(1,8) for a in ("serial","paired")}:
        raise ValueError("incomplete first order")
    total=[0,0];wins=tokens=0
    for h in range(1,8):
        (n,s),(m,p)=obs[h,"serial"],obs[h,"paired"]
        if n!=m or min(n,p,s)<=0:raise ValueError("invalid pair")
        total[0]+=s;total[1]+=p;wins+=s>p;tokens+=n
    return dict(tokens=tokens,pooled_ratio=total[0]/total[1],pair_wins=wins)

def control(study,final_pin):
    primary=read(study/"final.json",final_pin)
    require(primary["epoch_counts"]==[45,11] and primary["clock"]==digest(study/"clock.sha256"),"not the recovered clock")
    seals=ledger(study/"clock.sha256");cells={"tight":{},"wide":{}}
    for h,b,i,arm,rev in jobs(True):
        if rev:continue
        v=observe(study,b,arm,seals,i,h)
        cells[b][h,arm]=sum(v["emitted"]),v["timing"]["makespan_ns"]
    return {b:aggregate(obs) for b,obs in cells.items()}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("final")
    a=p.parse_args();print(json.dumps(control(a.study,a.final),sort_keys=True))
