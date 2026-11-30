"""CPU-only replay of five locked dense WMT teacher controls; never mix in chrF claims."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_marian_bands import GPU,SEAL,read,require
from harpq.wmt_panel import paired

ARMS=("fp32","w4","full","static","dynamic")
PANEL="b52fec53912fe62679f35e9f5db55cfa3aaf20a28edd33cf948ebb2830630842"
CAL="775c134486fbefe3afadb47412984fdb7f83ee614613eccb774c0f8b56d6bd1c"


def audit(root,pins):
    rows=read(root/"panel.json",PANEL)["rows"]
    docs=[r["doc"] for r in rows];lens=[len(r["tgt"]) for r in rows]
    ids=np.asarray([v for r in rows for v in r["tgt"]]);scores={};pred={};cells={}
    require(len(rows)==256 and len(ids)==18215 and len(set(docs))==170,"wrong panel")
    for arm,pin in zip(ARMS,pins,strict=True):
        z=read(root/"teacher"/(arm+".json"),pin)
        require((z["arm"],z["panel"],z["core"],z["cal"],z["device"])==(arm,PANEL,SEAL,CAL,GPU)
                and not z["free_generation"] and not z["streamed"],"wrong worker")
        loss=[]
        for row,r in zip(rows,z["rows"],strict=True):
            x=np.asarray(r["loss"])
            require(row["id"]==r["id"] and len(r["top1"])==len(x)==len(row["tgt"])
                    and np.isfinite(x).all() and min(x)>=0 and min(r["top1"])>=0 and max(r["top1"])<58101,
                    "incomplete or invalid scores")
            loss.append(x.sum())
        scores[arm]=loss
        top=np.asarray([v for r in z["rows"] for v in r["top1"]])
        pred[arm]=top
        cells[arm]=dict(nll=float(sum(loss)/len(ids)),target_top1=int((top==ids).sum()),
                        same_top1_fp32=int((top==pred["fp32"]).sum()))
    return dict(panel=PANEL,pins=pins,documents=170,targets=len(ids),cells=cells,
                dynamic_vs={k:paired(docs,lens,scores["dynamic"],scores[k]) for k in ARMS[:-1]},
                translation_gate="pending free-generation chrF2 and streamed confirmation")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs=5)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),sort_keys=True,allow_nan=False))
