"""Verify unchanged router coefficients across three last-block interventions, then score PPL."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_pair import ledger
from audit_granite_rtn8 import GROUP_REPORT
from audit_granite_selected import data,REF
from harpq.granite_headroom import bf16_values
from harpq.granite_last_language import compare
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

def bf16(root):
    one=root/"route-deterministic-v2";r=read(one/"result.json",REF)
    with data(one/"bf16-repeat.npz",r["live_pins"]["bf16"]) as f:a=f["plain0"]
    two=root/"group-deterministic-v1";r=read(two/"audit.json",GROUP_REPORT)
    c=read(two/"a/bf16/result.json",r["pins"][0])
    require((c["arm"],c["panel"],c["gpu"],c["deterministic"])==("bf16",GROUP_DEV,GPU,True),"wrong control")
    with data(two/"a/bf16/quality.npz",c["quality"]) as f:b=f["loss"]
    return a,b

def audit(study,pin):
    root=study.parent;file=study/"receipts.sha256";require(sha256_file(file)==pin,"wrong ledger")
    pins=ledger(file);require(set(pins)=={"admission.json","A/receipt.json","B/receipt.json"},"missing cohorts")
    verify_admission(GPU,read(study/"admission.json",pins["admission.json"]))
    oldpins=dict((p,h) for h,p in (line.split() for line in
            (Path(__file__).resolve().parents[1]/"docs/evidence/granite-rtn-mixed.sha256").read_text().splitlines()))
    arms=("dynamic","w8","bf16");out={}
    for label,pp,base in zip("AB",(DEV,GROUP_DEV),bf16(root),strict=True):
        r=read(study/label/"receipt.json",pins[f"{label}/receipt.json"]);k=f"rtn-mixed-v1/dynamic-{label}/result.json"
        require(r["panel"]==pp and r["dynamic"]==oldpins[k] and set(r["files"])=={v+".npz" for v in arms} and
                r["pack"]=="6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f","wrong source/arms")
        old=read(root/k,oldpins[k]);d=(root/k).parent
        with data(d/"quality.npz",old["quality"]) as f:native,top1=f["loss"],f["pred"]
        with data(d/"witness.npz",old["witness"]) as f:ordered=f["ordered"].reshape(64,64,24,8)
        cell=dict(full_bf16_ppl=float(np.exp(base.mean())));refg=None
        for arm in arms:
            n=arm+".npz"
            with data(study/label/n,r["files"][n]) as f:loss,pred,gates,routes=(f[k] for k in ("loss","pred","gates","routes"))
            require(loss.shape==pred.shape==(64,64) and np.isfinite(loss).all() and np.all(loss>=0)
                    and pred.dtype==np.dtype("<i4") and pred.min()>=0 and pred.max()<49152
                    and routes.dtype==np.uint8 and gates.shape==ordered.shape and np.array_equal(routes,ordered),"path mismatch")
            if arm=="dynamic":
                require(np.array_equal(loss,native) and np.array_equal(pred,top1),"dynamic control drift")
                refg=gates
                g=bf16_values(gates);require(np.all(g>=0) and np.allclose(g.sum(-1),1,rtol=0,atol=.004),"router gates")
            else:require(gates.dtype==refg.dtype and np.array_equal(gates,refg),"router coefficients differ")
            cell[arm]=compare(loss,native,base)
            cell[arm]["predictions_changed_vs_dynamic"]=int(np.count_nonzero(pred!=top1))
        out[label]=cell
    extra=[6*sum(projection_bill(p,4)[i]-projection_bill(p,3)[i] for p in ("input","output")) for i in (0,1)]
    return dict(receipts=pin,panels=out,targets_per_panel=4096,designed_extra_w8_file_h2d=extra,measured_io=False,
                diagnostic_pass=all(v["bf16"]["passes"] for v in out.values()),
                w8_pass=all(v["w8"]["passes"] for v in out.values()))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("pin");a=p.parse_args()
    print(json.dumps(audit(a.study,a.pin),sort_keys=True,allow_nan=False))
