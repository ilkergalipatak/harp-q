"""Weight-only fit. No tokenizer, language panels, accelerators or predictions are needed."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from harpq.granite_centroids import moments,calibration
from harpq.granite_progressive import BF16_INDEX
from harpq.integrity import sha256_file

def fit(assets,index,out):
    import torch
    from budget_scope import cgroup
    from granite_bf16_control import load_tensor
    from harpq.publication_assets import GRANITE
    from harpq.marian_assets import verify_asset
    cgroup(6);torch.set_num_threads(2)
    for name,spec in GRANITE[2].items():
        if name.endswith(".safetensors"):verify_asset(assets/name,*spec)
    inv=read(index,BF16_INDEX)["tensors"]
    raw=np.zeros((2,2,3,32),dtype="<f8")
    count=np.zeros((2,2),dtype=int)
    for l in range(24):
        for j,part in enumerate(("input","output")):
            ent=inv[f"model.layers.{l}.block_sparse_moe.{part}_linear.weight"]
            for e in range(32):
                w=load_tensor(assets,ent,e).float().numpy()
                require(w.shape==(1024,(1024,512)[j]),"projection shape")
                raw[j,e%2]+=moments(w);count[j,e%2]+=w.size
        if l%6==5:print("layers",l+1,flush=True)
    with (out/"moments.npz").open("xb") as f:np.savez(f,raw=raw,count=count)
    print(sha256_file(out/"moments.npz"),flush=True)

def report(out,pin):
    n=out/"moments.npz";require(sha256_file(n)==pin,"changed fit statistics")
    with np.load(n,allow_pickle=False) as f:raw,count=f["raw"],f["count"]
    require(count.tolist()==[[402653184]*2,[201326592]*2],"incomplete expert census")
    tables,report=calibration(raw)
    return dict(**report,source=BF16_INDEX,moments=pin,elements=count.tolist(),
                interpretation="HQRG3201-W6Centroid-v1",table_hex_le=tables.astype("<f2").tobytes().hex(),
                lookup_bytes=tables.nbytes)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fit",nargs=2,type=Path,metavar=("ASSETS","INDEX"));g.add_argument("--report");a=p.parse_args()
    if a.fit:fit(*a.fit,a.out)
    else:print(json.dumps(report(a.out,a.report),sort_keys=True,allow_nan=False))
