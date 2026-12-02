"""GPU-0 sequence for the registered symmetric headroom pilot. No downloads."""
import os
from pathlib import Path
import subprocess as sp
import sys
from budget_scope import cold_private
from harpq.integrity import sha256_file as H

GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
QPIN="5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32"


def launch():
    root=Path.cwd();base=Path(os.environ["DTH"]);exe=sys.executable
    tool=Path(os.environ["PK"])/"run_packed_thin.py"
    assert H(tool)=="426686cc55002721e7accae2d1acb27b60f849358e76400da8b60d1e338d727c"
    assert H(base/"tight/report-with-verdict.json")=="9c99ab4daf7951b89eedf112c423c248a9250d6d393da0b4c8cc9a8a208c7deb"
    assert H(base/"packed-vocab/report.json")=="27f029efb1b2ad717edbb570f8f57793a346e0982c4e2198a42aa41a1fb7db5f"
    gg=Path(os.environ["ROOTR"])/"mistral-external-history-v1/private/q4.gguf"
    assert H(gg)==QPIN and os.environ["CUDA_VISIBLE_DEVICES"]==GPU
    cells=["h.0",*[f"q.0.{i}" for i in range(4)],*[f"q.1.{i}" for i in reversed(range(4))],"h.1"]
    runner=["systemd-run","--user","--scope","--quiet","-p","MemoryHigh=1472M","-p","MemoryMax=1536M","-p","MemorySwapMax=0","--",exe,str(root/"reclaim_scope.py"),exe,"-u"]
    env=dict(os.environ,THIN_HOST_MIB="1536")
    for cell in cells:
        dest=root/cell;dest.mkdir(mode=0o700)
        if cell.startswith("q."):
            with (dest/"cold-pages").open("x") as f:print(cold_private(gg.parent,[gg]),file=f)
            _,period,row=cell.split(".")
            sp.run(runner+[str(root/"run_thin_qfour.py"),period,row,"--step-io"],cwd=dest,env=dict(env,G=str(gg)),check=True)
        else:
            with (dest/"board.csv").open("x") as f:
                mon=sp.Popen(["nvidia-smi","-i",GPU,"--query-gpu=uuid,memory.used","--format=csv,noheader,nounits","-lms","100"],stdout=f)
                try:sp.run(runner+[str(tool),cell[-1],"--archive-worker"],cwd=dest,env=env,check=True)
                finally:mon.terminate();mon.wait(timeout=10)
        print("sealed",cell,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    launch()
