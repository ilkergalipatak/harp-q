"""Replay every worker before computing the prospectively registered panel decisions."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import require
from audit_granite_workload import wave
from harpq.granite_workload import clock_panel,traffic_panel


def run(root,ledger,clock,*,tight=False):
    pins={n:h for h,n in (s.split() for s in ledger.read_text().splitlines())}
    build="build" if tight else "norm-build";ref=root.parent/"workload16-v1" if tight else root
    width=1 if tight else 2
    exe=pins[build+"/native/cuda/harpq_granite_full"];groups=set();arms={};periods=[];intervals=[]
    def collect(tag,cell,reverse):
        rows={};waves=[]
        for k in ((1,0) if reverse else (0,1)):
            folder=f"{tag}-{k}";pin=pins[folder+"/period.json"]
            w=wave(ref,root/folder,cell,k,reverse,pin,exe,tight=tight)
            require(w["scope"] not in groups,"duplicated scope");groups.add(w["scope"])
            require(w["passed"],"cannot qualify incomplete parity: "+folder)
            if tag.startswith("p"):
                receipt=json.loads((root/folder/"period.json").read_bytes())
                a,b=receipt["interval_ns"]
                require(0<a<b and (not intervals or intervals[-1][1]<=a),"overlap or wrong period/wave order")
                intervals.append((a,b))
            for r in w["rows"][2:]:rows[r["id"]]=r
            waves.append(pin)
        require(set(rows)==set(range(2,18)),"incomplete prompt panel")
        return [rows[q] for q in sorted(rows)],waves
    for cell in ("zero",f"frequency{width}",f"seeded{width}"):
        rows,p=collect(("q-" if tight else "norm-")+cell,cell,0)
        arms[cell]=dict(pins=p,file_h2d=[r["file_h2d"] for r in rows],
                        decode_file_h2d=[r["decode_file_h2d"] for r in rows],max_extra=max(r["max_extra"] for r in rows))
    t=traffic_panel([a["file_h2d"] for a in arms.values()])
    report=dict(arms=arms,traffic=t,qualification_new_forward_rows=336,qualification_new_projections=336*384)
    if clock:
        require(t["pass"],"traffic failed")
        for i,cell in enumerate(("zero",f"frequency{width}",f"frequency{width}","zero")):
            rows,_=collect(f"p{i}",cell,i%2)
            require([r["file_h2d"] for r in rows]==arms[cell]["file_h2d"],"timing changed traffic")
            periods.append([r["decode_ns"] for r in rows])
        report["clock"]=clock_panel(np.asarray(periods));report["clock_new_forward_rows"]=448
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("ledger",type=Path)
    p.add_argument("--clock",action="store_true");p.add_argument("--tight",action="store_true")
    a=p.parse_args();print(json.dumps(run(a.root,a.ledger,a.clock,tight=a.tight),sort_keys=True))
