"""Bound optional bytes, not latency, on the same sealed translation histories."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from audit_marian_clock import ARMS,ledger,parts,read,require
from audit_marian_policy_clock import EVIDENCE
from harpq.marian_retention_floor import floors
from screen_marian_two_ready import screen

LRU="9d1afda191453f743a742c53c5403a954a75e0420789c67cea9197c673137235"

def measure(wmt):
    old=screen(wmt)
    require(sha256((json.dumps(old,sort_keys=True)+"\n").encode()).hexdigest()==LRU,"wrong original LRU screen")
    pins=ledger(EVIDENCE/"marian-cache.sha256");cells={}
    def savings(base,new):return [1-n/b for b,n in zip(base,new,strict=True)]
    for cap in ("narrow","wide"):
        for arm in ARMS:
            key=f"{cap}/{arm}";d=wmt/"cache-v1"/key
            seq=[bytes.fromhex(r["bands"]) for r in parts(d,read(d/"manifest.json",pins[key+"/manifest.json"]))]
            require(len(seq)==256,"wrong panel")
            totals=[]
            for reverse,control in enumerate(old["cells"][key]["orders"]):
                s={"serial":[0,0],"paired":[0,0]}
                for a,b in zip(seq[::2],seq[1::2],strict=True):
                    f=floors(b,a,cap) if reverse else floors(a,b,cap)
                    for k,v in f.items():
                        for j,n in enumerate(v):s[k][j]+=n
                require(all(0<n<=limit for k in s for n,limit in zip(s[k],control[k],strict=True)),
                        "floor exceeds achieved bytes")
                totals.append(dict(floors=s,lru={k:control[k] for k in s},
                    paired_floor_vs_paired_lru=savings(control["paired"],s["paired"]),
                    paired_floor_vs_serial_floor=savings(s["serial"],s["paired"]),
                    paired_floor_vs_serial_lru=savings(control["serial"],s["paired"])))
            cells[key]=totals
    return dict(lru=LRU,pairs=128,cells=cells,deployable=False,measured_latency=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("wmt",type=Path)
    print(json.dumps(measure(p.parse_args().wmt),sort_keys=True,allow_nan=False))
