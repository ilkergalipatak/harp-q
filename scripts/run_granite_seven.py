"""Run all registered periods in sequence, without changing binaries or downloading data."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from audit_granite_seven import paths,qualification
from harpq.granite_seven import EXE,jobs,tag
from run_granite_live_ready import digest

def run(root,study):
    for clock in (False,True):
        for h,b,i,a,_ in jobs(clock):
            args=[sys.executable,Path(__file__).with_name("run_granite_live_ready.py"),root,study,b,a,EXE[b],"--pair-index",str(h)]
            if clock:args.extend(("--period",str(i),"--qual",qpin))
            subprocess.run(args,check=True)
            k=f"{b}/{tag(h,a,i)}";print(k,digest(study/k/"scope.json"),flush=True)
        ledger=study/("clock.sha256" if clock else "receipts.sha256")
        with ledger.open("x") as f:
            for key in paths(clock):print(digest(study/key),key,sep="  ",file=f)
        if not clock:
            q=qualification(study,digest(ledger));dest=study/"qualification.json"
            with dest.open("x") as f:print(json.dumps(q,sort_keys=True),file=f)
            qpin=digest(dest);print("QUALIFIED",qpin,flush=True)
        else:print("CLOCK",digest(ledger),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("study",type=Path)
    a=p.parse_args();run(a.root,a.study)
