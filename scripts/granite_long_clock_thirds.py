"""Secondary position strata, conditional on reproducing all sealed primary periods."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit_granite_full64_ahead import audit,cells
from audit_granite_pair import ledger
from audit_marian_bands import read,require
from harpq.granite_full64_ahead import clock_metrics,thirds
from harpq.integrity import sha256_file


def analyze(d,pin):
    require(sha256_file(d/"clock-result.sha256")==pin,"changed final manifest")
    p=ledger(d/"clock-result.sha256")
    require(set(p)=={"clock-admission.json","clock.sha256","clock-result.json"},"wrong final artifacts")
    for f,h in p.items():require(sha256_file(d/f)==h,"changed "+f)
    require(p["clock-admission.json"]=="04b7b445fd8a12aa205e0bc3e9649d3826bd6c5d67d312466a47c985fca4448e",
            "different two-panel admission")
    result=audit(d,"bf076bcc1304a799c1a3d7f04b2ff78298282ead40d653358514d1f1783634b6",
                 "c262f34e49c1ee952405468120e1542953b54976624481412a18810d011c8380",p["clock.sha256"])
    require(result==read(d/"clock-result.json",p["clock-result.json"]),"unreproducible primary clock")
    times={b:[] for b in ("tight","wide")}
    for b,tag,_ in cells(True):
        base=d/b/tag;w=result["workers"][b+"/"+tag]
        r=read(base/"period.json",w["period"]);log=base/"native.log"
        require(sha256_file(log)==r["log"],"changed monotonic step records")
        steps=np.asarray([v.split()[1:] for v in log.read_text().splitlines() if v.startswith("GNCACHE ")],
                         dtype="i8").reshape(10,64,6)
        times[b].append(steps[2:,16:,5])
    caps={}
    for b,x in times.items():
        require(clock_metrics(x,b)==result["budgets"][b],"different primary time observations")
        caps[b]=thirds(x,b)
    return dict(primary=p["clock-result.json"],primary_passes=result["passes"],caps=caps,
                all_thirds=all(x["consistent"] for x in caps.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("pin")
    a=p.parse_args();print(json.dumps(analyze(a.study,a.pin),sort_keys=True,allow_nan=False))
