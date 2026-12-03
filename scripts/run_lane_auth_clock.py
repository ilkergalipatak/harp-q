"""Run the sealed two-tier graph with 0=original, 1/2=native fail-closed verification."""
import argparse
import ctypes as C
import json
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import torch
from paired_io import Raw
from run_packed_thin import run
from certify_thin_common import GPU,gpu_lock
try:from harpq.lane_group_auth import GroupAuth
except ModuleNotFoundError as exc:
    if exc.name!="harpq.lane_group_auth":raise
    from lane_group_auth import GroupAuth


def clock(block,workers,*,panel=None):
    ctx=nullcontext()
    if workers:
        auth=GroupAuth(Path(os.environ["GQ"])/"lane.so",workers,
                       C.CDLL(os.environ["C"]).hq_crc32c,C.CDLL("libcrypto.so.3").SHA256)
        def checked(bank,k,row):
            auth.verify(k,bank.buf[k],bank.ix[0],bank.ix[1],row)
            bank.count[k]+=1
            return bytearray(bank.buf[k])  # same ownership contract as the original
        ctx=patch.object(Raw,"checked",checked)
    with ctx:
        v=run(block,True,True) if panel is None else run(block,True,True,panel=panel)
    v["workers"]=workers
    if panel is not None:v["panel"]=panel
    with open("worker.json","x") as f:json.dump(v,f,sort_keys=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("block",type=int,choices=(0,1));ap.add_argument("workers",type=int,choices=(0,1,2))
    ap.add_argument("--panel",type=int,choices=range(4))
    args=ap.parse_args()
    with gpu_lock(GPU),torch.inference_mode(),torch.jit.optimized_execution(False):
        clock(args.block,args.workers,panel=args.panel)
