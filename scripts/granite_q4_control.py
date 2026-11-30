"""Seal a conventional Q4_K_M and score exactly the existing Granite development IDs."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess

import numpy as np

from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from budget_scope import cgroup,save
from granite_external_run import GGUF,RECORD,INPUTS,LIBS
from harpq.integrity import sha256_file
from harpq.granite_pressure import verify_q6_types

Q4="fec9e0ea8971e08270abcce8cef5971cb2ed12fe13a018f34b5e445335b2fe8d"
Q6="9dc154d8b3dd082566799ee80be55dc5b52fbb0b599e797327a31bf3891e5669"
EXE="7023438c29337687f677878d35950ec5ef112e0dd44dc5b6a038ae166e977bd3"
TOOL="9f0ebb5a878bb836f571d3e30f4791b923e6463c5fe1d123bbd46d7c36d22588"


def seal(a):
    import gguf
    cgroup(6)
    model=Q6 if a.recipe=="q6" else Q4
    require([sha256_file(p) for p in (a.source,a.model,a.quantizer)]==[GGUF,model,TOOL],"wrong conversion")
    src,q=(gguf.GGUFReader(str(p)) for p in (a.source,a.model))
    inv=lambda r:{t.name:tuple(t.shape.tolist()) for t in r.tensors}
    require(inv(src)==inv(q) and len(q.tensors)==242 and
            int(q.get_field("general.file_type").contents())==int(gguf.LlamaFileType.MOSTLY_Q6_K if model==Q6
                                                                 else gguf.LlamaFileType.MOSTLY_Q4_K_M),"invalid K-quant inventory")
    kinds=Counter(t.tensor_type.name for t in q.tensors)
    if model==Q6:verify_q6_types(kinds)
    else:require(kinds["Q4_K"]>0 and kinds["Q6_K"]>0,"not mixed K-quant")
    save(a.out,dict(gguf=model,source=GGUF,quantizer=TOOL,types=dict(kinds),
                    tensors=len(q.tensors),bytes=a.model.stat().st_size,payload=sum(int(t.n_bytes) for t in q.tensors)))
    print(sha256_file(a.out))


def score(a):
    cgroup(6);meta=read(a.seal,a.pin)
    require(a.layers==4 or (a.layers==25 and a.recipe=="q6"),"unregistered placement")
    require(meta["gguf"]==sha256_file(a.model)==(Q6 if a.recipe=="q6" else Q4) and sha256_file(a.exe)==EXE and
            all(sha256_file(a.libs/k)==v for k,v in LIBS.items()) and os.environ["CUDA_VISIBLE_DEVICES"]==GPU,"runtime identity")
    r=dict(seal=a.pin,exe=EXE,gpu=GPU,inputs=INPUTS,panels=[DEV,GROUP_DEV])
    if a.layers!=4:r["layers"]=a.layers
    for name,mode,ids in (("fixed","fixed",INPUTS),("A","quality",read(a.a,DEV)["rows"]),("B","quality",read(a.b,GROUP_DEV)["rows"])):
        path=a.out/(name+".bin");log=a.out/(name+".log")
        with path.open("xb") as raw,log.open("xb") as err:
            subprocess.run([a.exe,a.model,str(a.layers),mode],input=" ".join(map(str,np.ravel(ids))).encode(),stdout=raw,stderr=err,check=True,timeout=600)
        require(f"offloaded {a.layers}/25 layers to GPU" in log.read_text(),"wrong GPU placement")
        if mode=="fixed":
            require(np.isfinite(np.fromfile(path,"<f4").reshape(14,49152)).all(),"bad fixed scores")
        else:
            v=np.fromfile(path,RECORD).reshape(64,64)
            require(np.array_equal(v["target"],np.asarray(ids)[:,1:]) and np.isfinite(v["loss"]).all() and
                    v["loss"].min()>=0 and v["pred"].min()>=0 and v["pred"].max()<49152,"invalid scored target")
        r[name]=sha256_file(path)
    save(a.out/"result.json",r);print(sha256_file(a.out/"result.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    for mode,keys in (("seal","source model quantizer out"),("score","seal model exe libs a b out")):
        q=sub.add_parser(mode)
        for key in keys.split():q.add_argument(key,type=Path)
        q.add_argument("--recipe",choices=("q4","q6"),default="q4")
        if mode=="score":
            q.add_argument("pin");q.add_argument("--layers",type=int,choices=(4,25),default=4)
    args=p.parse_args();(seal if args.mode=="seal" else score)(args)
