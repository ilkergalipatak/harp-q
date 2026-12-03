"""Fresh HARP/Python, HARP/C++ and native-Q4 scopes interleaved on one physical GPU."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import numpy as np
from budget_scope import cold_private
from harpq.conditional_up import CAL_INPUT
from harpq.integrity import sha256_file as H
try:from harpq.lane_replication import check_inputs
except ModuleNotFoundError as exc:
    if exc.name!="harpq.lane_replication":raise
    from lane_replication import check_inputs

GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
PARENT="539b32af58ba470d8c926a0199772972c79fd88b0c2ba2acec4704a10f8f0502"
Q4="5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32"
CELLS=("q.0.40","q.0.41","h.0.0","h.2.0",
       "h.2.1","h.0.1","q.0.42","q.0.43",
       "q.0.44","h.0.2","h.2.2","q.0.45",
       "q.0.46","h.2.3","h.0.3","q.0.47","q.1.47","q.1.40")


def launch():
    root=Path.cwd();rc=Path(os.environ["RC"]);gq=Path(os.environ["GQ"]);py=sys.executable
    gg=Path(os.environ["ROOTR"])/"mistral-external-history-v1/private/q4.gguf"
    ids=Path(os.environ["I"]);assert H(ids)==CAL_INPUT and H(gg)==Q4
    assert H(gq/"report.json")==PARENT and H(gq/"lane.so")=="fc7a9dfd1f6b533ec34eeb5ebec9712ba188e6127982af53856e53e2e0860f3e"
    assert H(Path(os.environ["C"]))=="5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c"
    assert H(Path("/usr/lib/x86_64-linux-gnu/libcrypto.so.3"))=="5385f0436ac2e284ba8c5fb1488874057c29c04be72dea32add832694f381e28"
    assert os.environ["CUDA_VISIBLE_DEVICES"]==GPU
    pins=check_inputs(np.fromfile(ids,"<i8").reshape(64,64))
    sources={n:H(root/n) for n in ("run_lane_auth_clock.py","run_packed_thin.py","run_thin_qfour.py",
                                   "run_thin_mistral.py","lane_replication.py","launch_lane_replication.py")}
    with open("design.json","x") as f:json.dump(dict(inputs=CAL_INPUT,rows=pins,cells=CELLS,source=sources,parent=PARENT),f,sort_keys=True)
    runner=["systemd-run","--user","--scope","--quiet","-p","MemoryHigh=1472M","-p","MemoryMax=1536M",
            "-p","MemorySwapMax=0","--",py,str(rc/"reclaim_scope.py"),py,"-u"]
    env=dict(os.environ,THIN_HOST_MIB="1536",OMP_WAIT_POLICY="PASSIVE",OMP_DYNAMIC="FALSE",G=str(gg))
    for cell in CELLS:
        dest=root/cell;dest.mkdir(mode=0o700)
        kind,k,n=cell.split(".")
        if kind=="q":
            with (dest/"cold-pages").open("x") as f:print(cold_private(gg.parent,[gg]),file=f)
            sp.run(runner+[str(root/"run_thin_qfour.py"),k,n,"--step-io","--replication"],cwd=dest,env=env,check=True)
        else:
            with (dest/"board.csv").open("x") as f:
                mon=sp.Popen(["nvidia-smi","-i",GPU,"--query-gpu=uuid,memory.used",
                              "--format=csv,noheader,nounits","-lms","100"],stdout=f)
                try:
                    sp.run(runner+[str(root/"run_lane_auth_clock.py"),str(int(n)%2),k,"--panel",n],cwd=dest,env=env,check=True)
                finally:mon.terminate();mon.wait(timeout=10)
        print("sealed",cell,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    launch()
