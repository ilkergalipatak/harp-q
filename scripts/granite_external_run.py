"""Isolated native llama worker. No HF oracle scores or publisher shard mounts."""
import argparse,os,subprocess
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from budget_scope import cgroup
from harpq.integrity import sha256_file
from prepare_marian_bands import save

GGUF="6161d36de6fb27504ef37ddabfabe246719082df8cdbb35137b71d11c1458d04"
LAYOUT="3871ff20a9f9fd3e605ee4339c562da3f04d14bd140cf3bbf0d8501320fcbeec"
LIBS={"libllama.so":"90f20a9d91046b6a2e8711f06b500c32c4be403c7cb7435c31b12660b728e12c",
      "libggml.so":"5c52058a0f874897116c0ed87d1cc95d11cde0015181552e0d0cab15558c5da9",
      "libggml-cuda.so":"9ae8d6f32b1aa5685ad1911fb20c94e65d4f509d03d067dd0ea8c39501516066",
      "libggml-cpu.so":"4ef3d8197676b8ff29843ac63cd47299cb360f07e9fd30fb8dbd38f9de4e31f7",
      "libggml-base.so":"456295990f954ebece84ea651d47bec46eb2e13d01f397d921ec3c9897edd490"}
INPUTS=[[1318,4253,28089,821,225,35,34],[16016,3741,20573,1412,322,13587,438]]
RECORD=np.dtype([("target","<i4"),("pred","<i4"),("loss","<f8")])


def run(a):
    cg=cgroup(6);meta=read(a.layout,LAYOUT)
    require(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and sha256_file(a.gguf)==meta["gguf"]==GGUF and
            all(sha256_file(a.libs/k)==v for k,v in LIBS.items()),"unchecked runtime")
    require(sha256_file(a.exe)==a.exe_pin,"unsealed executable")
    def call(name,mode,ids):
        raw=a.out/(name+".bin");log=a.out/(name+".log")
        with raw.open("xb") as o,log.open("xb") as e:
            subprocess.run([str(a.exe),str(a.gguf),str(a.layers),mode],stdout=o,stderr=e,check=True,
                           input=" ".join(map(str,np.asarray(ids).ravel())).encode(),timeout=600)
        require(f"offloaded {a.layers}/25 layers to GPU" in log.read_text(),"unverified layer allocation")
        return raw
    result=dict(gpu=GPU,layers=a.layers,exe=a.exe_pin,gguf=GGUF,layout=LAYOUT,libs=LIBS,inputs=INPUTS,panels=[DEV,GROUP_DEV])
    fixed=call("fixed","fixed",INPUTS)
    require(fixed.stat().st_size==14*49152*4,"incomplete vocabulary rows")
    result["fixed"]=sha256_file(fixed)
    for k,path,h in (("A",a.a,DEV),("B",a.b,GROUP_DEV)):
        ids=np.asarray(read(path,h)["rows"])
        require(ids.shape==(64,65),"bad development input")
        raw=call(k,"quality",ids);arr=np.fromfile(raw,dtype=RECORD).reshape(64,64)
        require(np.array_equal(arr["target"],ids[:,1:]) and np.isfinite(arr["loss"]).all() and
                np.all(arr["loss"]>=0) and np.all((arr["pred"]>=0)&(arr["pred"]<49152)),"invalid scoring")
        result[k]=sha256_file(raw)
    result["host_peak"]=int((cg/"memory.peak").read_text())
    save(a.out/"result.json",result);print(sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("layers",type=int,choices=(4,25))
    for k in ("gguf","layout","exe","libs","a","b","out"):p.add_argument(k,type=Path)
    p.add_argument("exe_pin");run(p.parse_args())
