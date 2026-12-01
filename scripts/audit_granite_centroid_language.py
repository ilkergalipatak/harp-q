"""Offline replay of exact midpoint controls and all new token/layer refinement choices."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_last_language import bf16
from audit_granite_pair import ledger
from audit_granite_selected import data
from fit_granite_centroids import report as fit_report
from harpq.granite_last_language import compare
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

FIT="9c74f5df1c90934782657d79e2367c054f87a17e0c38c1d1cc347e5ae9864648"
MAN="6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f"

def audit(study,pin):
    fit=study.parent;root=fit.parent;desc=read(fit/"fit.json",FIT)
    require(desc==fit_report(fit,desc["moments"]) and desc["passes"] and desc["lookup_bytes"]==128,"changed fit")
    file=study/"receipts.sha256";require(sha256_file(file)==pin,"changed ledger");pins=ledger(file)
    cells={f"{a}-{p}/receipt.json" for a in ("midpoint","centroid") for p in "AB"}
    require(set(pins)==cells|{"admission.json","weights.json"},"missing cohort")
    verify_admission(GPU,read(study/"admission.json",pins["admission.json"]))
    proof=read(study/"weights.json",pins["weights.json"])
    require(proof==dict(interpretation=desc["interpretation"],fit=FIT,manifest=MAN,matrices=1536,
                        elements=1207959552,exact=True),"incomplete full weight witness")
    oldpins={p:h for h,p in (ln.split() for ln in
             (Path(__file__).resolve().parents[1]/"docs/evidence/granite-rtn-mixed.sha256").read_text().splitlines())}
    result={}
    for p,pp,original in zip("AB",(DEV,GROUP_DEV),bf16(root),strict=True):
        k=f"rtn-mixed-v1/dynamic-{p}/result.json";old=read(root/k,oldpins[k]);d=(root/k).parent
        with data(d/"quality.npz",old["quality"]) as f:dyn,pred0=f["loss"],f["pred"]
        with data(d/"witness.npz",old["witness"]) as f:ids0=f["ordered"]
        scores={}
        for arm in ("midpoint","centroid"):
            path=f"{arm}-{p}/receipt.json";rec=read(study/path,pins[path]);folder=(study/path).parent
            require((rec["arm"],rec["fit"],rec["panel"],rec["manifest"],rec["weights"])==
                   (arm,FIT,pp,MAN,pins["weights.json"]),"wrong arm or codec")
            with data(folder/"quality.npz",rec["quality"]) as f:loss,pred,routes=f["loss"],f["pred"],f["routes"]
            with data(folder/"witness.npz",rec["witness"]) as f:order,applied=f["ordered"],f["applied"]
            require(order.shape==(4096,24,8) and order.dtype==np.uint8 and order.max()<32 and
                    applied.shape==(2,4096,24) and np.all(applied==3) and pred.shape==loss.shape==(64,64)
                    and pred.min()>=0 and pred.max()<49152 and np.isfinite(loss).all() and np.all(loss>=0)
                    and np.array_equal(np.sort(order,axis=-1),routes.reshape(4096,24,8))
                    and np.all(np.diff(np.sort(order.astype(int),axis=-1),axis=-1)>0),"wrong quota, scores or routes")
            if arm=="midpoint":
                require(rec["quality"]==old["quality"] and np.array_equal(ids0,order),"legacy path drifted")
            scores[arm]=dict(**compare(loss,dyn,original),predictions_changed=int((pred!=pred0).sum()),
                             top8_set_agreement=float((np.sort(order,-1)==np.sort(ids0,-1)).all(-1).mean()),
                             top2_set_agreement=float((np.sort(order[:,:,:2],-1)==np.sort(ids0[:,:,:2],-1)).all(-1).mean()))
        result[p]=dict(**scores,full_bf16_ppl=float(np.exp(original.mean())))
    return dict(ledger=pin,fit=FIT,panels=result,passes=all(v["centroid"]["passes"] for v in result.values()),
                measured_runtime=False,targets_per_panel=4096)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("pin")
    a=p.parse_args();print(json.dumps(audit(a.study,a.pin),sort_keys=True,allow_nan=False))
