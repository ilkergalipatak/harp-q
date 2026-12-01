"""Reconcile tokenwise NLL deltas with packet identity changes from certified GPU outputs."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_centroid_language import audit
from audit_granite_control import read,require
from audit_granite_pair import ledger
from audit_granite_selected import data
from harpq.granite_routing_effects import localization

PIN="e3461c91bde6d251fbb61b3ba82f1acc6c2263dfcbdcfe5314f605e7a11adc64"
FINAL="e65f3e7a7c859e13ebf5ee6fb218dfcd335e092a84e4e3204ea1e3392786787c"

def artifacts(study,pins,p,arm):
    folder=study/f"{arm}-{p}";key=f"{arm}-{p}/receipt.json"
    rec=read(folder/"receipt.json",pins[key])
    with data(folder/"quality.npz",rec["quality"]) as f:loss,pred=f["loss"],f["pred"]
    with data(folder/"witness.npz",rec["witness"]) as f:ids=f["ordered"]
    return loss,pred,ids

def analyze(study):
    prior=read(study/"final.json",FINAL);checked=audit(study,PIN)
    require(prior["ledger"]==checked["ledger"]==PIN and checked["passes"] is False,"wrong primary")
    pins=ledger(study/"receipts.sha256");panels={}
    for p in "AB":
        m,mp,mi=artifacts(study,pins,p,"midpoint");c,cp,ci=artifacts(study,pins,p,"centroid")
        v=localization(mi,ci,m,c,mp,cp)
        require(np.isclose(v["ratio"],prior["panels"][p]["centroid"]["vs_dynamic"]["ratio"],rtol=1e-14,atol=0),
                "different overall PPL change")
        panels[p]=v
    return dict(primary=FINAL,panels=panels,causal=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    print(json.dumps(analyze(p.parse_args().study),sort_keys=True,allow_nan=False))
