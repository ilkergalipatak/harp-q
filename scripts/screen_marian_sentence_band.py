"""Replay the original authored development panel only; this does not score a new policy."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_marian_bands import ARMS,GPU,SEAL,read,require
from harpq.marian_audit import audit_reads
from harpq.marian_sentence_band import counts

PRIOR="2c3575a4be14d11a4e31abeb387268f1cdc231c1783f4d5f7912241cab1ee9ed"


def screen(d):
    old=read(d/"audit.json",PRIOR);seal=read(d/"core/seal.json",SEAL);panel=read(d/"core/panel.json",seal["panel"])
    pins=dict(zip(ARMS,old["pins"],strict=True));traces={}
    for arm in ("cal","static","oracle","dynamic"):
        a=read(d/(arm+"-run/result.json"),pins[arm])
        rows=panel["cal" if arm=="cal" else "test"];ends=np.cumsum([len(r["tgt"]) for r in rows]).tolist()
        require((a["arm"],a["gpu"],a["seal"])==(arm,GPU,SEAL) and a["ends"]==ends and
                a["ids"]==[v for row in rows for v in row["tgt"]],"wrong arm or target tape")
        x=np.asarray([[item[1] for item in layer] for layer in a["rows"]])
        if arm=="cal":
            fixed=[int(np.bincount(r,minlength=8).argmax()) for r in x]
            require(len(rows)==4 and fixed==a["fixed"]==old["fixed"],"static calibration changed")
        file,h2d=audit_reads(arm,a["rows"],ends[-1],fixed)
        traces[arm]=x
    require(len(ends)==12 and ends[-1]==101 and np.array_equal(traces["oracle"],traces["dynamic"]),
            "wrong developer panel or physical trajectory")
    per=counts(traces["dynamic"],ends,fixed)
    errors={k:sum(r[k] for r in per) for k in ("first","static","modal")}
    wins=sum(r["first"]<r["static"] for r in per);ties=sum(r["first"]==r["static"] for r in per)
    return dict(sentences=12,later_selections=sum(r["positions"] for r in per)*6,errors=errors,
                wins=wins,ties=ties,losses=12-wins-ties,per_sentence=per,
                original_file_h2d=[file,h2d],modeled_cold_file_h2d=[12*6*40960,12*6*32768],
                next_gpu=bool(errors["static"] and 10*errors["first"]<=9*errors["static"] and wins>=7),
                measured_candidate_quality=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path)
    print(json.dumps(screen(p.parse_args().archive),sort_keys=True,allow_nan=False))
