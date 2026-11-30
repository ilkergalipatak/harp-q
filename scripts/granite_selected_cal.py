"""Fit per-layer static priority on the separate W6 calibration panel."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from budget_scope import cgroup_mib
from granite_bf16_control import GPU
from granite_interval_dev import GROUP_DEV
from granite_prefix_witness import read
from granite_progressive_run import create
from harpq.granite_selected import counts_from_routes
from harpq.integrity import sha256_file
from harpq.marian_assets import verify_asset
from harpq.publication_assets import GRANITE
from prepare_marian_bands import save


def start(assets,packed=False,*,host_mib=6144):
    cgroup_mib(host_mib);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if (os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU or torch.cuda.device_count()!=1
            or torch.cuda.get_device_name(0)!="NVIDIA GeForce RTX 4090"):
        raise ValueError("physical GPU 0 required")
    for name,spec in GRANITE[2].items():
        if not packed or not name.endswith(".safetensors"):verify_asset(assets/name,*spec)


@torch.inference_mode()
def run(a):
    start(a.assets)
    rows=np.asarray(read(a.panel,GROUP_DEV)["rows"],dtype="i8")
    if rows.shape!=(64,65):raise ValueError("wrong calibration size")
    model=create(SimpleNamespace(backend="dense",assets=a.assets),3)
    routes=[]
    for row in rows:
        o=model(input_ids=torch.from_numpy(row[:-1]).cuda()[None],use_cache=False,output_router_logits=True)
        routes.append(torch.stack([z.topk(8,1).indices for z in o.router_logits],1).byte().cpu().numpy())
    ids=np.concatenate(routes)
    path=a.out/"routes.npy"
    with path.open("xb") as f:np.save(f,ids,allow_pickle=False)
    save(a.out/"fit.json",dict(panel=GROUP_DEV,gpu=GPU,routes=sha256_file(path),counts=counts_from_routes(ids).tolist()))
    print(sha256_file(a.out/"fit.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","panel","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
