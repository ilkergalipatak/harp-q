"""Pin all 14 detailed qualifications before timing, replay each independent scope."""
import argparse,json
from pathlib import Path
from audit_granite_live_ready import OLD,observe,read,require,ledger
from run_granite_live_ready import PANEL,digest
from harpq.granite_seven import EXE,jobs,tag,summarize

def names(clock):
    return [f"{b}/{tag(h,a,i)}" for h,b,i,a,_ in jobs(clock)]

def paths(clock):
    return [v+s for v in names(clock) for s in ("-admission.json","/scope.json")]

def chronology(intervals,prev=0,*,cut=None):
    for i,(start,stop) in enumerate(intervals):
        if i==cut:
            if start>=prev:raise ValueError("missing registered clock reset")
            prev=0
        if not (prev<=start<stop):raise ValueError("overlap or wrong epoch")
        prev=stop

def replay(study,pin,clock,prev=0,groups=None,*,cut=None):
    file=study/("clock.sha256" if clock else "receipts.sha256")
    require(digest(file)==pin,"ledger changed");seals=ledger(file)
    require(set(seals)==set(paths(clock)),"missing or extraneous scope")
    workers={};groups=set() if groups is None else set(groups)
    for h,b,i,arm,_ in jobs(clock):
        k=f"{b}/{tag(h,arm,i)}";r=observe(study,b,arm,seals,i,h)
        start,stop=r["interval"]
        require(r["group"] not in groups,"reused scope")
        groups.add(r["group"]);workers[k]=r
    chronology([r["interval"] for r in workers.values()],prev,cut=cut)
    return workers

def qualification(study,pin):
    return dict(prior=OLD,panel=PANEL,binaries=EXE,ledger=pin,exact=True,workers=replay(study,pin,False))

def admitted(study,pin):
    q=read(study/"qualification.json",pin)
    require(q["prior"]==OLD and q["panel"]==PANEL and q["binaries"]==EXE and q["exact"] is True and
            set(q["workers"])==set(names(False)) and digest(study/"receipts.sha256")==q["ledger"],"unqualified panel")
    return q

def report(study,qpin,cpin,*,recovered=False):
    q=admitted(study,qpin);require(q==qualification(study,q["ledger"]),"qualified workers differ")
    last=max(row["interval"][1] for row in q["workers"].values())
    if recovered:
        from resume_granite_seven import verify_recovery
        verify_recovery(study)
    workers=replay(study,cpin,True,last,{row["group"] for row in q["workers"].values()},cut=45 if recovered else None)
    cells={b:{} for b in EXE}
    for h,b,i,a,rev in jobs(True):
        row=workers[f"{b}/{tag(h,a,i)}"]
        baseline=q["workers"][f"{b}/{tag(h,'paired',None)}"]
        require(row["emitted"]==(baseline["emitted"][::-1] if rev else baseline["emitted"]),"wrong stop")
        if a=="paired":
            require(row["reads_file_h2d_guest"][:3]==baseline["reads_file_h2d_guest"][:3]
                    and row["shared"]==baseline["shared"] and row["mixed"]==baseline["mixed"],"wrong expert path")
        cells[b][h,a,rev]=row
    budgets={b:summarize(x) for b,x in cells.items()}
    return dict(**({"interrupted":True,"epoch_counts":[45,11]} if recovered else {}),
                qualification=qpin,clock=cpin,excluded_exploratory_pair=0,budgets=budgets,
                joint_pass=all(b["passes"] for b in budgets.values()),exact=True,
                clock_scopes=len(workers),qual_scopes=len(q["workers"]),
                peaks={b:{k:max(v[k] for key,v in workers.items() if key.startswith(b+"/"))
                          for k in ("host_peak","device_peak")} for b in EXE},external_claim=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    p.add_argument("qualification");p.add_argument("clock");p.add_argument("--recovered",action="store_true");a=p.parse_args()
    print(json.dumps(report(a.study,a.qualification,a.clock,recovered=a.recovered),sort_keys=True,allow_nan=False))
