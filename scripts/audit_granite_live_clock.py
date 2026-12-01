"""Verify all eight independent native service clocks, then summarize within each cap."""
import argparse
import json
from pathlib import Path
from audit_granite_live_ready import audit,ledger,observe,require
from harpq.granite_live_ready import clock_job
from harpq.two_ready_stats import compare_clock
from run_granite_live_ready import MAPS,digest,read_qualified

def report(study,qpin,pin):
    q=read_qualified(study,qpin,audit)
    require(digest(study/"clock.sha256")==pin,"unsealed timing periods")
    seals=ledger(study/"clock.sha256");cells={};workers={}
    tags=[f"{b}/p{i}-{clock_job(b,i)[0]}" for b in MAPS for i in range(4)]
    require(set(seals)=={t+s for t in tags for s in ("-admission.json","/scope.json")},"incomplete clock")
    scopes={v["group"] for v in q["workers"].values()}
    for j,tag in enumerate(tags):
        b=tag.split("/")[0];i=j%4;arm,rev=clock_job(b,i)
        v=workers[tag]=observe(study,b,arm,seals,i);base=q["workers"][b+"/"+arm]
        require(v["exe"]==base["exe"] and v["emitted"]==(base["emitted"][::-1] if rev else base["emitted"])
                and v["group"] not in scopes,"clock not independently admitted")
        scopes.add(v["group"])
        # Share the established two-order statistic; only its two cohort labels differ.
        cohort=2 if b=="tight" else 4
        cells[f"g{cohort}-p{j}-{arm}"]=dict(timing=v["timing"],file_h2d=v["reads_file_h2d_guest"][1:3],
                                           tokens=sum(v["emitted"]))
    stats=compare_clock(cells)
    return dict(qualification=qpin,clock=pin,workers=workers,
                budgets={"tight":stats["2"],"wide":stats["4"]},external_claim=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    p.add_argument("qualification");p.add_argument("clock")
    a=p.parse_args();print(json.dumps(report(a.study,a.qualification,a.clock),sort_keys=True,allow_nan=False))
