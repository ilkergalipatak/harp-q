"""Matched Granite file-layout qualification and clock from sealed raw workers."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from audit_granite_workload import wave
from harpq.granite_extent import check_ranges,verify_study_order
from harpq.granite_workload import clock_panel

FORECAST={"tight":(48822,16054,11922997248,11727667200),"wide":(42126,14368,10277388288,10987732992)}


def run(root,ledger,budget,clock):
    pins={name:h for h,name in (line.split() for line in ledger.read_text().splitlines())}
    tight=budget=="tight";cell="frequency1" if tight else "frequency2";base=root/budget
    exe=pins[budget+"/build/native/cuda/harpq_granite_full"];groups=set();end=0;arms={};periods=[]
    def collect(tag,layout,rev):
        nonlocal end
        rows={};peaks=[];seals=[]
        for k in ((1,0) if rev else (0,1)):
            d=base/f"{tag}-{k}";pin=pins[f"{budget}/{d.name}/period.json"]
            r=read(d/"period.json",pin);require(r.get("layout")==layout,"wrong requested layout")
            w=wave(root.parent/"workload16-v1",d,cell,k,rev,pin,exe,tight=tight)
            require(w["passed"] and w["scope"] not in groups,"parity or duplicate cgroup");groups.add(w["scope"])
            start,stop=r["interval_ns"]
            require(end<=start<stop,"overlap/wrong order");end=stop
            tr=np.loadtxt(d/"io.txt",dtype="i8").reshape(10,7,384,8)
            obs=np.array([list(map(int,l.split()[1:])) for l in (d/"native.log").read_text().splitlines()
                          if l.startswith("GNRANGE ")]).reshape(10,7,7)
            for i,item in enumerate(w["rows"]):
                for t in range(7):
                    require(obs[i,t,:3].tolist()==[i,t,int(layout=="extents")],"wrong counter event")
                    check_ranges(tr[i,t],layout,obs[i,t,3:])
                if i>=2:
                    rows[item["id"]]=(item["decode_ns"],obs[i,4:,3:].sum(0).tolist(),item["decode_file_h2d"])
            peaks.append([w["host_peak"],w["engine_peak"]]);seals.append(pin)
        require(set(rows)==set(range(2,18)),"missing prompt")
        times,calls,bills=(np.asarray(v) for v in zip(*(rows[q] for q in sorted(rows)),strict=True))
        summary=dict(workers=seals,peak_host_engine=np.max(peaks,axis=0).tolist(),
                     opens_reads_file_offsets=calls.sum(0).tolist(),file_h2d=bills.sum(0).tolist())
        return summary,times,np.column_stack((calls,bills))
    qualified={}
    for layout in ("stages","extents"):
        arms[layout],_,qualified[layout]=collect("q-"+layout,layout,0)
    a,b=arms["stages"],arms["extents"]
    require(np.array_equal(qualified["stages"][:,-2:],qualified["extents"][:,-2:]),"different bytes per prompt")
    require((a["opens_reads_file_offsets"][1],b["opens_reads_file_offsets"][1],*b["file_h2d"])==FORECAST[budget],
            "physical calls/traffic do not reproduce the registered forecast")
    out=dict(budget=budget,qualification=arms)
    if clock:
        measures=[]
        for j,layout in enumerate(("stages","extents","extents","stages")):
            s,ns,counts=collect(f"p{j}",layout,j%2)
            require(np.array_equal(counts,qualified[layout]),"clock changed prompt I/O")
            periods.append(ns);measures.append(s)
        c=clock_panel(np.asarray(periods));c["stages"]=c.pop("zero");c["extents"]=c.pop("frequency")
        out.update(clock=c,periods=measures)
    return out


def pair(root,ledger):
    """Require the two qualifications and clocks to be disjoint, in the registered order."""
    reports={b:run(root,ledger,b,True) for b in ("tight","wide")}
    intervals=[]
    for phase in ("qualification","periods"):
        for budget,r in reports.items():
            seq=list(r[phase].items()) if phase=="qualification" else list(enumerate(r[phase]))
            for tag,v in seq:
                clock=phase=="periods";order=(1,0) if clock and tag%2 else (0,1)
                prefix=f"p{tag}" if clock else "q-"+tag
                for k,h in zip(order,v["workers"],strict=True):
                    d=root/budget/f"{prefix}-{k}";w=read(d/"period.json",h);a,b=w["interval_ns"]
                    intervals.append((w["group"],a,b))
    return dict(budgets=reports,distinct_scopes=verify_study_order(intervals))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("ledger",type=Path)
    p.add_argument("budget",choices=("tight","wide","pair"));p.add_argument("--clock",action="store_true");a=p.parse_args()
    result=pair(a.root,a.ledger) if a.budget=="pair" else run(a.root,a.ledger,a.budget,a.clock)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
