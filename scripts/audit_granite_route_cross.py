"""Offline verification of two development panels under the frozen four-arm intervention."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_pair import ledger
from audit_granite_selected import data
from harpq.granite_routing_effects import contrast
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from localize_granite_centroid import artifacts,FINAL,PIN

WEIGHTS="a918f609fc8879466e0eeb8c30d157f787e8940c586e1876a97248503ef18564"
ARMS=("M","C","MM","CC","MC","CM")

def verify_dispatch(ids,gates,donor_ids,donor_gates):
    require(ids.dtype==np.uint8 and gates.dtype==np.dtype("<u2")
            and ids.shape==gates.shape and ids.shape[-1]==8,"wrong tape layout")
    coeff=(gates.astype("<u4")<<16).view("<f4")
    require(np.isfinite(coeff).all() and (coeff>=0).all() and (coeff<=1).all()
            and np.all(np.abs(coeff.sum(-1)-1)<=.004),"invalid gate coefficients")
    require(np.array_equal(ids,donor_ids) and np.array_equal(gates,donor_gates),
            "wrong ordered routes or gate words")

def audit(study,pin):
    old=study.parent/"language-v1";prior=read(old/"final.json",FINAL)
    f=old/"receipts.sha256"
    require(sha256_file(f)==PIN and prior["ledger"]==PIN and not prior["passes"],"wrong controls")
    originals=ledger(f)
    f=study/"receipts.sha256";require(sha256_file(f)==pin,"changed ledger");pins=ledger(f)
    require(set(pins)=={"admission.json","weights.json","A/receipt.json","B/receipt.json"},"incorrect cohort")
    verify_admission(GPU,read(study/"admission.json",pins["admission.json"]))
    require(sha256_file(study/"weights.json")==pins["weights.json"]==originals["weights.json"]==WEIGHTS,
            "expert witness changed")
    result={}
    for p,pp in zip("AB",(DEV,GROUP_DEV),strict=True):
        rec=read(study/p/"receipt.json",pins[f"{p}/receipt.json"])
        require((rec["panel"],rec["weights"],rec["control"])==(pp,WEIGHTS,PIN)
                and set(rec["files"])=={arm+".npz" for arm in ARMS},"wrong panel or arm")
        refs={k:artifacts(old,originals,p,v) for k,v in (("M","midpoint"),("C","centroid"))}
        natural={};losses={};scores={}
        for arm in ARMS:
            donor=arm[-1];old_loss,old_pred,old_ids=refs[donor];name=arm+".npz"
            with data(study/p/name,rec["files"][name]) as z:
                require(set(z.files)=={"loss","pred","routes","gates","depth"},"wrong arrays")
                loss,pred,ids,gates,depth=(z[k] for k in ("loss","pred","routes","gates","depth"))
            require(ids.shape==(64,64,24,8) and depth.shape==(64,2,24,64) and depth.dtype==np.uint8
                    and np.all(depth==3),"wrong W8 prefix for router top two")
            require(loss.shape==pred.shape==(64,64) and loss.dtype==np.dtype("<f8") and pred.dtype==np.dtype("<i4")
                    and np.isfinite(loss).all() and (loss>=0).all() and pred.min()>=0 and pred.max()<49152,
                    "wrong scores")
            if len(arm)==1:natural[donor]=gates
            verify_dispatch(ids,gates,old_ids.reshape(ids.shape),natural[donor])
            if len(arm)==1 or arm[0]==donor:
                require(np.array_equal(loss.view("<u8"),old_loss.view("<u8")) and np.array_equal(pred,old_pred),
                        "self replay not bit-exact")
            if len(arm)==2:
                losses[arm]=loss
                scores[arm]=dict(ppl=float(np.exp(loss.mean())),changed_predictions_vs_MM=int((pred!=refs["M"][1]).sum()))
        result[p]=dict(scores=scores,effects=contrast(losses))
    return dict(ledger=pin,primary=FINAL,targets_per_panel=4096,panels=result,
                self_replay_bit_exact=True,donor_dispatch_bit_exact=True,measured_runtime=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path);parser.add_argument("pin")
    a=parser.parse_args();print(json.dumps(audit(a.study,a.pin),sort_keys=True,allow_nan=False))
