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
RELAXED="74306993c7cd7695054d6df364256afe8dc9c64beea3b0ec8367164c335152b8"

def measure(wmt,relaxed=None):
    if relaxed is not None:
        relaxed=read(relaxed,RELAXED)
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
                    x,y=(b,a) if reverse else (a,b)
                    f=floors(x,y,cap,bypass=relaxed is None)
                    for k,v in f.items():
                        for j,n in enumerate(v):s[k][j]+=n
                require(all(0<n<=limit for k in s for n,limit in zip(s[k],control[k],strict=True)),
                        "floor exceeds achieved bytes")
                if relaxed is not None:
                    prior=relaxed["cells"][key][reverse]
                    require(all(prior["lru"][k]==control[k] and
                                all(v<=n for v,n in zip(prior["floors"][k],s[k],strict=True))
                                for k in s),"mandatory fill beat relaxed floor")
                    if cap=="narrow":
                        require(all(s[k][1]==control[k][1] for k in s),"one-slot H2D must be exact")
                totals.append(dict(floors=s,lru={k:control[k] for k in s},
                    paired_floor_vs_paired_lru=savings(control["paired"],s["paired"]),
                    paired_floor_vs_serial_floor=savings(s["serial"],s["paired"]),
                    paired_floor_vs_serial_lru=savings(control["serial"],s["paired"])))
            cells[key]=totals
    result=dict(lru=LRU,pairs=128,cells=cells,deployable=False,measured_latency=False)
    if relaxed is not None:result.update(relaxed=RELAXED,mandatory_fill=True)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("wmt",type=Path)
    p.add_argument("--mandatory-against",type=Path,help="sealed output of the relaxed study")
    a=p.parse_args()
    print(json.dumps(measure(a.wmt,a.mandatory_against),sort_keys=True,allow_nan=False))
