"""Train-only full-model crossing of expert matrix precisions. No disk-clock claim."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from audit_granite_control import read,require
from budget_scope import cgroup
from granite_bf16_control import GPU
from granite_interval_dev import DEV
from granite_progressive_run import create,score
from harpq.granite_progressive import dense_weight
from harpq.granite_projection_probe import ARMS
from harpq.integrity import sha256_file
from harpq.marian_assets import verify_asset
from harpq.publication_assets import GRANITE
from prepare_marian_bands import save

CONTROL="c15dcc3a8f7f4d3b305063c76ff3b5039c4f26d41803b25221da84db40c46561"


@torch.inference_mode()
def run(a):
    cgroup(6);torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")==GPU and torch.cuda.device_count()==1
            and torch.cuda.get_device_name(0)=="NVIDIA GeForce RTX 4090","physical GPU 0")
    for name,spec in GRANITE[2].items():verify_asset(a.assets/name,*spec)
    control=read(a.control/"result.json",CONTROL)
    model=create(SimpleNamespace(backend="dense",assets=a.assets),0)
    for part in ("input","output"):
        if a.arm not in ("bf16",part+"_bf16"):
            for layer in model.model.layers:
                w=getattr(layer.block_sparse_moe,part+"_linear").weight
                for e in range(32):
                    w[e].copy_(torch.from_numpy(dense_weight(w[e].float().cpu().numpy(),3)))
    pin=score(model,a.panel,a.out,DEV,64)
    if a.arm in ("bf16","w6"):
        k="bf16" if a.arm=="bf16" else "native"
        p=a.control/(k+"-repeat.npz")
        require(sha256_file(p)==control["live_pins"][k],"wrong control")
        with np.load(p,allow_pickle=False) as c,np.load(a.out/"quality.npz",allow_pickle=False) as f:
            require(np.array_equal(c["plain0"],f["loss"]) and np.array_equal(c["plain1"],f["pred"])
                    and np.array_equal(np.sort(c["plain2"],axis=-1).transpose(0,2,1,3),
                                       f["routes"]),"native controls did not reproduce")
    save(a.out/"result.json",dict(arm=a.arm,panel=DEV,control=CONTROL,gpu=GPU,quality=pin))
    print(a.arm,pin,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("arm",choices=ARMS)
    for k in ("assets","panel","control","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
