"""Descriptive external quality comparator on the locked micro development panel only."""
from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_confirmation import EXECUTABLE
from harpq.integrity import sha256_file
from harpq.qconfirm import chunk_pin
from q_gate_stripes import GPU
from read_budget_gguf import score_gguf
from score_llama_control import GGUF

DEV="b106bd7447817bd8b756529e4f4aed2b935ff57202f360cfc8d2707d7525bff0"


def run(a):
    cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    hybrid=getattr(a,"hybrid_q4",False)
    if hybrid and a.chunk is None:raise ValueError("hybrid comparator requires frozen confirmation panel")
    if (a.seal is None)!=(a.chunk is None):raise ValueError("incomplete confirmation binding")
    if a.second_seal is not None and a.seal is None:raise ValueError("second source without a seal")
    pin=DEV if a.seal is None else chunk_pin(a.seal,a.chunk,a.second_seal)
    if (sha256_file(a.exe),sha256_file(a.gguf),sha256_file(a.panel))!=(EXECUTABLE,GGUF,pin):
        raise ValueError("external score provenance")
    ids=np.load(a.panel,allow_pickle=False)
    if ids.shape!=(64,65) or ids.dtype!=np.int64:raise ValueError("panel geometry")
    windows=[];pieces=[]
    for i,x in enumerate(np.split(ids,2)):
        dest=a.out/str(i);panel=a.out/(str(i)+".npy");np.save(panel,x,allow_pickle=False)
        score_gguf(SimpleNamespace(exe=a.exe,gguf=a.gguf,mode="q4_k_m",out=dest),panel,sha256_file(panel),
                   layers=14 if hybrid else 33)
        report=dest/"report.json";windows+=json.loads(report.read_bytes())["windows"];pieces.append(sha256_file(report))
    with (a.out/"result.json").open("x") as f:
        json.dump(dict(panel=pin,exe=EXECUTABLE,gguf=GGUF,idle=idle,gpu=GPU,windows=windows,parts=pieces,
                       **({"gpu_layers":14} if hybrid else {})),
                  f,sort_keys=True,allow_nan=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("panel","exe","gguf","out"):p.add_argument(k,type=Path)
    p.add_argument("--seal",type=Path);p.add_argument("--chunk",type=int)
    p.add_argument("--second-seal")
    p.add_argument("--hybrid-q4",action="store_true")
    with wsl.gpu_lock(GPU):run(p.parse_args())
