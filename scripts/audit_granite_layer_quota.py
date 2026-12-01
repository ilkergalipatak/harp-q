"""Use previously sealed fixed-input BF16 words; no training, GPU, lookahead or new panels."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from audit_granite_headroom import source
from audit_granite_pair import ledger
from audit_granite_selected import data
from harpq.granite_headroom import bf16_values
from harpq.granite_layer_quota import curves,allocate,evaluate
from harpq.integrity import sha256_file

FIRST="f59f612def56beef159679b2e979038c9b70b48e309a86804198460dfa30a1c8"

def previous(study):
    old=read(study/"result.json",FIRST);require(old["passes"] is False,"unexpected first experiment")
    return old,source(study,old["capture"])

def reduce(study,dest,p):
    old,cap=previous(study);rec=read(study/p/"receipt.json",cap[f"{p}/receipt.json"])
    require(sha256_file(study/"compact.sha256")==old["compact"],"changed prior curves")
    compact=ledger(study/"compact.sha256");name=f"compact-{p}.npz"
    with data(study/name,compact[name]) as f:gates,base=f["gates"],f["errors"][...,0]
    out=np.empty((8,64,24,9),dtype="<f8")
    for i in range(8):
        key=f"expert-{i}.npy";pp=study/p/key
        require(sha256_file(pp)==rec["files"][key],"changed raw expert outputs")
        values=np.load(pp,mmap_mode="r",allow_pickle=False)
        require(values.shape==(24,3,64,8,1024),"wrong raw material")
        for l,v in enumerate(values):out[i,:,l]=curves(gates[i,:,l],*bf16_values(v))
    require(np.allclose(out[...,2],base,rtol=1e-13,atol=1e-13),"baseline pair failed to replay")
    with (dest/f"{p}.npy").open("xb") as f:np.save(f,out,allow_pickle=False)

def report(study,dest,pin):
    old,_=previous(study);file=dest/"curves.sha256";require(sha256_file(file)==pin,"wrong quota ledger")
    hashes=ledger(file);require(set(hashes)=={"A.npy","B.npy"},"wrong quota roster")
    arrays={p:data(dest/f"{p}.npy",hashes[f"{p}.npy"]) for p in "AB"}
    quotas={p:allocate(x.sum(axis=(0,1))[None],48)[0] for p,x in arrays.items()}
    res={p:evaluate(arrays[p],quotas[other]) for p,other in (("A","B"),("B","A"))}
    for p,v in res.items():
        require(np.isclose(v["squared_error"]["native"],old["panels"][p]["squared_error"]["native"],rtol=1e-13),
                "different aggregate baseline")
    return dict(previous=FIRST,curves=pin,panels=res,passes=all(x["passes"] for x in res.values()),
                measures_speed=False,measures_ppl=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("study","dest"):p.add_argument(name,type=Path)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--reduce",choices="AB");g.add_argument("--curves")
    a=p.parse_args()
    if a.reduce:reduce(a.study,a.dest,a.reduce)
    else:print(json.dumps(report(a.study,a.dest,a.curves),sort_keys=True,allow_nan=False))
