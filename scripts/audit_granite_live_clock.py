"""Verify all eight independent native service clocks, then summarize within each cap."""
import argparse
import json
from pathlib import Path
from audit_granite_live_ready import audit,ledger,observe,require
from harpq.granite_live_ready import clock_job
from harpq.two_ready_stats import compare_clock
from run_granite_live_ready import MAPS,digest,read_qualified

def order_lockstep(qualified,workers):
    # The JSON key order is not chronological. Validate actual timestamps
    # in the registered order; sorting timestamps would hide period swaps.
    q=[f"{b}/{a}" for b in MAPS for a in ("separate","paired")]
    clocks=[f"{b}/p{i}-{clock_job(b,i,lockstep=True)[0]}" for b in MAPS for i in range(4)]
    require(set(q)==set(qualified) and set(clocks)==set(workers),"wrong scope roster")
    seq=[qualified[k]["interval"] for k in q]+[workers[k]["interval"] for k in clocks]
    require(all(0<x<y for x,y in seq) and all(a[1]<=b[0] for a,b in zip(seq,seq[1:])),
            "out-of-order qualification or clock")

def report(study,qpin,pin,*,lockstep=False):
    q=read_qualified(study,qpin,lambda s,p:audit(s,p,lockstep=lockstep))
    require(digest(study/"clock.sha256")==pin,"unsealed timing periods")
    seals=ledger(study/"clock.sha256");cells={};workers={}
    tags=[f"{b}/p{i}-{clock_job(b,i,lockstep=lockstep)[0]}" for b in MAPS for i in range(4)]
    require(set(seals)=={t+s for t in tags for s in ("-admission.json","/scope.json")},"incomplete clock")
    scopes={v["group"] for v in q["workers"].values()}
    for j,tag in enumerate(tags):
        b=tag.split("/")[0];i=j%4;arm,rev=clock_job(b,i,lockstep=lockstep)
        v=workers[tag]=observe(study,b,arm,seals,i,lockstep=lockstep);base=q["workers"][b+"/"+arm]
        require(v["exe"]==base["exe"] and v["emitted"]==(base["emitted"][::-1] if rev else base["emitted"])
                and v["group"] not in scopes,"clock not independently admitted")
        scopes.add(v["group"])
        # Share the established two-order statistic; only its two cohort labels differ.
        cohort=2 if b=="tight" else 4
        label="serial" if arm=="separate" else arm  # comparison helper's baseline label
        cells[f"g{cohort}-p{j}-{label}"]=dict(timing=v["timing"],file_h2d=v["reads_file_h2d_guest"][1:3],
                                           tokens=sum(v["emitted"]))
    stats=compare_clock(cells)
    if lockstep:
        order_lockstep(q["workers"],workers)
        for v in stats.values():
            separate=v["arms"]["separate"]=v["arms"].pop("serial");pair=v["arms"]["paired"]
            v["passes_control"]=min(v["order_ratios"])>1 and all(x<y for x,y in zip(pair["file_h2d"],separate["file_h2d"],strict=True))
    return dict(qualification=qpin,clock=pin,workers=workers,
                budgets={"tight":stats["2"],"wide":stats["4"]},external_claim=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    p.add_argument("qualification");p.add_argument("clock")
    p.add_argument("--lockstep",action="store_true")
    a=p.parse_args();print(json.dumps(report(a.study,a.qualification,a.clock,lockstep=a.lockstep),sort_keys=True,allow_nan=False))
