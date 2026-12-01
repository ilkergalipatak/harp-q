"""Pin all 14 detailed qualifications before timing, replay each independent scope."""
from pathlib import Path
from audit_granite_live_ready import OLD,observe,read,require,ledger
from run_granite_live_ready import PANEL,digest
from harpq.granite_seven import EXE,jobs,tag

def names(clock):
    return [f"{b}/{tag(h,a,i)}" for h,b,i,a,_ in jobs(clock)]

def paths(clock):
    return [v+s for v in names(clock) for s in ("-admission.json","/scope.json")]

def replay(study,pin,clock,prev=0,groups=None):
    file=study/("clock.sha256" if clock else "receipts.sha256")
    require(digest(file)==pin,"ledger changed");seals=ledger(file)
    require(set(seals)==set(paths(clock)),"missing or extraneous scope")
    workers={};groups=set() if groups is None else set(groups)
    for h,b,i,arm,_ in jobs(clock):
        k=f"{b}/{tag(h,arm,i)}";r=observe(study,b,arm,seals,i,h)
        start,stop=r["interval"]
        require(prev<=start<stop and r["group"] not in groups,"overlap, wrong sequence or reused scope")
        groups.add(r["group"]);prev=stop;workers[k]=r
    return workers

def qualification(study,pin):
    return dict(prior=OLD,panel=PANEL,binaries=EXE,ledger=pin,exact=True,workers=replay(study,pin,False))

def admitted(study,pin):
    q=read(study/"qualification.json",pin)
    require(q["prior"]==OLD and q["panel"]==PANEL and q["binaries"]==EXE and q["exact"] is True and
            set(q["workers"])==set(names(False)) and digest(study/"receipts.sha256")==q["ledger"],"unqualified panel")
    return q
