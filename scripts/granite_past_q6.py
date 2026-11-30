"""Q6_K past-0/past-8 control. Only development inputs and conventional weights mounted."""
import argparse,os,subprocess
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from budget_scope import cgroup,save
from granite_external_run import LIBS,RECORD
from granite_q4_control import Q6
from harpq.granite_past import PAST_PINS
from harpq.integrity import sha256_file

EXE="f2cb937dedc736d850b2f97a8112af72baebf3cb95b769fa008e66e5610114bd"
COLD={"A":"20e27ac6ccc95ce3681defa5514b25e0b2e5f5cd12d489264448b575e3cbc63f",
      "B":"43e39ee7dc52c19927b5348ec912a00bad8aea3eb621dccc5eaa51c2f41e4b07"}


def run(a):
    cgroup(6)
    require(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and sha256_file(a.exe)==EXE and sha256_file(a.model)==Q6
            and all(sha256_file(a.libs/k)==v for k,v in LIBS.items()),"unverified model/runtime")
    res=dict(gpu=GPU,model=Q6,exe=EXE,layers=4,inputs=PAST_PINS)
    for k,pin in PAST_PINS.items():
        rows=np.array(read(a.inputs/(k+".json"),pin)["rows"]);require(rows.shape==(64,73),"expected extended IDs")
        for width,mode in ((0,"quality"),(8,"quality-past8")):
            ids=rows[:,8-width:];path=a.out/f"{k}{width}.bin";log=a.out/f"{k}{width}.log"
            with path.open("xb") as f,log.open("xb") as err:
                subprocess.run([a.exe,a.model,"4",mode],input=" ".join(map(str,ids.flat)).encode(),
                               stdout=f,stderr=err,check=True,timeout=600)
            require("offloaded 4/25 layers to GPU" in log.read_text(),"incorrect placement")
            x=np.fromfile(path,RECORD).reshape(64,64)
            require(np.array_equal(x["target"],rows[:,9:]) and np.isfinite(x["loss"]).all() and x["loss"].min()>=0
                    and x["pred"].min()>=0 and x["pred"].max()<49152,"invalid score")
            digest=sha256_file(path)
            require(width==8 or digest==COLD[k],"no-prefix control changed")
            res[k+str(width)]=digest
    save(a.out/"result.json",res);print(sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("exe","libs","model","inputs","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
