"""Re-audit both sealed 64-position cohorts before starting any repaired clock."""
import argparse
import json
from pathlib import Path

from audit_granite_full64_ahead import audit
from audit_granite_pair import ledger
from audit_marian_bands import require
from harpq.integrity import sha256_file


def admit(regression,confirmation,old_pins,new_pins):
    require(regression["exact"] is True and confirmation["exact"] is True,
            "a numerical qualification failed")
    require("roster" not in regression and confirmation.get("roster")=="four-controls-six-new"
            and regression["common"]!=confirmation["common"],"missing independent roster")
    exes={}
    for b in ("tight","wide"):
        key=b+"/build/native/cuda/harpq_granite_full"
        require(old_pins[key]==new_pins[key],"changed worker at "+b)
        exes[b]=old_pins[key]
    return dict(executables=exes,regression=regression["common"],confirmation=confirmation["common"])


def replay(d,result_pin,confirmation):
    roster=d/"result.sha256"
    require(sha256_file(roster)==result_pin,"changed result manifest")
    p=ledger(roster)
    require(set(p)=={"qualification.json","common.sha256","qual.sha256"},"wrong result roster")
    for name,h in p.items():require(sha256_file(d/name)==h,"changed "+name)
    got=audit(d,p["common.sha256"],p["qual.sha256"],confirmation=confirmation)
    require(got==json.loads((d/"qualification.json").read_text()),"non-reproducible qualification")
    return got,ledger(d/"common.sha256")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("regression","confirmation"):
        p.add_argument(name,type=Path);p.add_argument(name+"_pin")
    a=p.parse_args()
    r,rp=replay(a.regression,a.regression_pin,False)
    c,cp=replay(a.confirmation,a.confirmation_pin,True)
    print(json.dumps(admit(r,c,rp,cp),sort_keys=True))
