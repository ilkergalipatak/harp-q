"""No clocks. Audit first, then reprice the 16 prompt positions only."""
from argparse import ArgumentParser
import json
from pathlib import Path
from audit_micro_wire import PERIODS,archive,audit,read,require
from harpq.micro_prefill import prefill_bill

def run(root,swap,host,ledger):
    verified=audit(root,swap,host,ledger)
    pins={name:h for h,name in (line.split() for line in ledger.read_text().splitlines())}
    out={}
    for tag in PERIODS:
        if "physical" not in tag:continue
        d=root/tag;p=read(d/"result.json",pins[tag+"/result.json"])["panels"]["own"]
        _,c=archive(d/"own.npz",p["archive"],verified["periods"][tag]["positions"])
        steps=p["steps"][:16];s=prefill_bill(c[:16],[r["base"] for r in steps])
        require(s["serial_file_h2d"]==[sum(sum(r[k][i] for k in ("base","pages","embedding"))
                    for r in steps) for i in (0,1)])
        s["observed_guest_read_bytes"]=sum(r["guest_read_bytes"] for r in steps)
        out[tag]=s
    return out

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("study","swap","host","ledger"):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(run(a.study,a.swap,a.host,a.ledger),sort_keys=True))
