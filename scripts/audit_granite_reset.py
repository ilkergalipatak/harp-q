"""Audit the four paired development cells and the independent native two-history proof."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_full import audit as native
from audit_granite_selected import data
from granite_read_floor import REFERENCE
from harpq.granite_full import qualify_pair
from harpq.granite_past import FIT_FOR,PAST_PINS
from harpq.granite_progressive import quality_delta
from harpq.granite_reset import verify_resets
from harpq.integrity import sha256_file


def pins(f):
    return {name:h for h,name in (line.split() for line in f.read_text().splitlines())}


def audit(root,ledger):
    new=pins(ledger);pr=root.parent;past=pr/"past8-v1"
    oldfile=ledger.with_name("granite-past8.sha256")
    require(sha256_file(oldfile)=="a3830464bc7e866f05ef1bbd48f61b6b1eebd156ad169f95e46f80b3d1bd9ae5","changed past ledger")
    old=pins(oldfile);cells={};checked=0
    for k,other in (("A","B"),("B","A")):
        rows=np.asarray(read(past/"inputs"/(k+".json"),PAST_PINS[k])["rows"])
        require(rows.shape==(64,73),"bad input geometry")
        olddir=pr/"rtn-mixed-v1"/("w6-"+k);cold=read(olddir/"result.json",FIT_FOR[other])
        for width in (0,8):
            loss={}
            for arm in ("reset","w6","bf16","dynamic"):
                fresh=arm in ("reset","w6");d=(root if fresh else past)/(arm+"-"+k)
                r=read(d/"result.json",(new if fresh else old)[d.name+"/result.json"])
                require((r["gpu"],r["arm"],r["panel"],r["fit"])==
                        (GPU,arm,PAST_PINS[k],FIT_FOR[k] if arm=="dynamic" else None),"wrong receipt")
                with data(d/f"prefix{width}.npz",r[str(width)]) as z:
                    v,p=z["loss"],z["pred"]
                    require(v.shape==p.shape==(64,64) and np.isfinite(v).all() and v.min()>=0 and
                            np.issubdtype(p.dtype,np.integer) and p.min()>=0 and p.max()<49152 and
                            np.array_equal(z["targets"],rows[:,9:]),"wrong scores or targets")
                    loss[arm]=v
                    if fresh:
                        verify_resets(z["ordered"],z["applied"],64,64+width,always_w6=arm=="w6")
                        checked+=64*(64+width)*24
                    if arm=="w6" and width==0:
                        with data(olddir/"quality.npz",cold["quality"]) as baseline:
                            require(np.array_equal(v,baseline["loss"]) and np.array_equal(p,baseline["pred"]),"cold W6 changed")
            cells[k+str(width)]=dict(ppl={arm:float(np.exp(v.mean())) for arm,v in loss.items()},
                reset_vs={arm:quality_delta(loss["reset"],loss[arm],64) for arm in ("dynamic","w6","bf16")},
                w6_vs_dynamic=quality_delta(loss["w6"],loss["dynamic"],64))
    f=root/"oracle/oracle.json";pin=new["oracle/oracle.json"];ref=read(f,pin)
    orig=read(pr/"rtn-cache-v1/frequency4/result.json",REFERENCE)
    require(ref["inputs"]==orig["inputs"] and ref["gpu"]==GPU and ref["policy"]=="reset" and
            all(a[key][0]==b[key][0] for a,b in zip(ref["witness"],orig["witness"],strict=True)
                for key in ("logits","ordered")),"reset steps should match always-refine")
    workers=[native(root/d,f,new[d+"/period.json"],pin) for d in ("final1","final2")]
    qualify_pair(*workers)
    final_pin=new["final-build/native/cuda/harpq_granite_full"]
    controls=[native(root/d,pr/"rtn-cache-v1/frequency4/result.json",new[d+"/period.json"]) for d in ("always1","always2")]
    qualify_pair(*controls)
    require(workers[0]["exe"]==controls[0]["exe"]==final_pin,"wrong executable")
    baseline=read(pr/"native-granite-v1/full-v1/pair.json","fc10dfd2d11da6fc66a06dff2fa5fe301443ba4c2096532f2c2b75610ce25e25")
    qualify_pair(*baseline["workers"])
    require(all(controls[0][k]==baseline["workers"][0][k] for k in ("scores","routes","io")),"previous policy changed")
    deltas=[[a-b for a,b in zip(w["file_bytes_per_token"],v["file_bytes_per_token"],strict=True)]
            for w,v in zip(baseline["workers"],workers,strict=True)]
    require(deltas==[[0, *([21<<20]*6)]*2]*2,"unexpected measured savings")
    return dict(cells=cells,quality_gate=all(c["reset_vs"]["dynamic"]["pass_1pct"] for c in cells.values()),
                per_panel_targets=4096,checked_layer_positions=checked,independent_data_used=False,
                native_pair=True,workers=workers,always_regression=[v["period"] for v in controls],
                file_bytes_saved_per_history_pair=sum(deltas[0]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("ledger",type=Path)
    a=p.parse_args();print(json.dumps(audit(a.root,a.ledger),sort_keys=True,allow_nan=False))
