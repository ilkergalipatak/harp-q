"""Freeze prompt-only mounts and audit native feedback without reading model weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_granite_control import read, require
from audit_granite_workload import CONTEXT32, wave
from granite_native_period import feed_history
from granite_residence_floor import ORACLE, QUAL


def verify_choices(scores,choices):
    z=np.asarray(scores);ids=np.asarray(choices)
    require(z.ndim==3 and z.shape[:2]==ids.shape and np.isfinite(z).all()
            and np.array_equal(z.argmax(axis=-1),ids),"choices differ from actual first-argmax logits")


def prompts(root,k):
    panel=read(root/"input/prompts.json",CONTEXT32)
    rows=panel["warmups"]+panel["prompts"][8*k:8*k+8]
    require(k in (0,1) and len(rows)==10 and all(len(r)==16 for r in rows),"wrong prompt panel")
    return "".join(" ".join(map(str,r))+"\n" for r in rows).encode()


def audit(root,study,pins):
    entries=[line.split() for line in pins.read_text().splitlines()]
    ledger={p:h for h,p in entries}
    expected={f"{b}/{p}" for b in ("tight","wide")
              for p in ("build/native/cuda/harpq_granite_full","w0/period.json","w1/period.json")}
    require(len(entries)==len(expected) and set(ledger)==expected,"incomplete feedback ledger")
    qual=read(root/"compact-v1/qualification.json",QUAL)
    groups=set();results={}
    for b,g in (("tight",1),("wide",2)):
        exe=ledger[f"{b}/build/native/cuda/harpq_granite_full"]
        summary=[];whole=np.zeros(2,"i8");reported=set()
        for k in (0,1):
            d=study/b/f"w{k}";pin=ledger[f"{b}/w{k}/period.json"];r=read(d/"period.json",pin)
            p=prompts(root,k)
            require(r["input_mode"]=="prompt-only-native" and r["prompt_sha"]==hashlib.sha256(p).hexdigest()
                    and (study/f"prompts-{k}.txt").read_bytes()==p and r["layout"]=="extents","worker input")
            full,choices=feed_history(p,(d/"native.log").read_text().splitlines(),32,49152)
            require(full.decode().splitlines()==r["inputs"] and hashlib.sha256(full).hexdigest()==r["history_sha"],
                    "changed recorded native inputs")
            verify_choices(np.memmap(d/"scores.bin","<f4",mode="r").reshape(10,32,49152),choices)
            w=wave(root,d,f"frequency{g}",k,0,pin,exe,tight=b=="tight",extended_oracle=ORACLE)
            require(w["passed"] and w["scope"] not in groups,"reference mismatch or reused scope")
            groups.add(w["scope"])
            for row in w["rows"]:
                if row["id"]<2:continue
                require(row["id"] not in reported,"repeated measured request")
                reported.add(row["id"]);whole+=row["file_h2d"]
            summary.append(dict(receipt=pin,peak_host=w["host_peak"],peak_engine=w["engine_peak"]))
        bill=qual["budgets"][b]["qualification"]["extents"]["whole_file_h2d"]
        require(reported==set(range(2,18)) and whole.tolist()==bill,"changed whole-request traffic or missing prompts")
        results[b]=dict(workers=summary,generated_ids=16*16,full_rows=16*32,ordered_routes=16*32*24,
                        whole_file_h2d=bill)
    return dict(prompt_only=True,latency=False,oracle=ORACLE,layout="extents",scopes=len(groups),budgets=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("study",type=Path)
    p.add_argument("--ledger",type=Path);a=p.parse_args()
    if a.ledger:print(json.dumps(audit(a.root,a.study,a.ledger),sort_keys=True))
    else:
        for k in (0,1):
            raw=prompts(a.root,k);dest=a.study/f"prompts-{k}.txt"
            with dest.open("xb") as f:f.write(raw)
            print(hashlib.sha256(raw).hexdigest(),dest.name)
