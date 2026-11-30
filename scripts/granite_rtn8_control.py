"""Standalone deterministic expert RTN8 group32 reference; no progressive packets."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import torch
from granite_interval_dev import DEV,GROUP_DEV
from granite_progressive_run import create,score
from granite_selected_cal import start
from granite_bf16_control import GPU
from harpq.granite_intervals import rtn
from prepare_marian_bands import save


@torch.inference_mode()
def run(a):
    start(a.assets)
    pin={"A":DEV,"B":GROUP_DEV}[a.arm]
    model=create(SimpleNamespace(backend="dense",assets=a.assets),4,lambda w,d:rtn(w,8,32))
    s=score(model,a.panel,a.out,pin,64)
    save(a.out/"result.json",dict(panel=pin,quality=s,method="RTN8-g32",gpu=GPU,deterministic=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("arm",choices=("A","B"))
    for k in ("assets","panel","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
