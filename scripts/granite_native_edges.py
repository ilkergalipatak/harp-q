"""Publisher-derived all-prefix GEMV oracle and optional/malformed packet controls."""
import argparse,json,shutil
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from budget_scope import save
from granite_dot_geometry import bf
from granite_read_floor import MANIFEST
from harpq.granite_experts import tensor_bytes
from harpq.granite_progressive import BF16_INDEX,name_for
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file

CASES=[(f"p{p}d{d}","whole",p,d,d) for p in range(2) for d in range(1,5)]+[
    ("suffix","suffix",0,4,3),("hole","hole",0,4,1),("base","base",0,4,0),("corrupt","corrupt",0,4,0)]

def prepare(a):
    import torch
    torch.use_deterministic_algorithms(True)
    index=read(a.index,BF16_INDEX);m=read(a.manifest,MANIFEST)
    require(sha256_file(a.x)=="d381b0795c06ff77aff69319ea51545812f9b4f9933199aa89fa85bce7cb5b85","changed inputs")
    x=(np.fromfile(a.x,"<u2",count=1024).astype("<u4")<<16).view("<f4")
    expected={};cpu={}
    for p,part in enumerate(("input","output")):
        en=index["tensors"][f"model.layers.0.block_sparse_moe.{part}_linear.weight"]
        raw=tensor_bytes(a.assets,en,28);require(sha256(raw).hexdigest()==en[3][28],"original expert")
        c=1024 if not p else 512;w=(np.frombuffer(raw,"<u2").astype("<u4")<<16).view("<f4").reshape(-1,32)
        s=(np.max(abs(w),axis=1,keepdims=True)/127).astype("f2").astype("f4")
        mag=np.rint(abs(w)/np.where(s>0,s,1)).clip(0,127).astype("i4")
        for d in range(1,5):
            width=4**(4-d);level=((mag//width)*width+(width-1)*.5).astype("f4")
            dense=(bf(np.where(np.signbit(w),-s,s)*level)<<16).view("<f4").reshape(1024,c)
            cpu[p,d]=(dense.astype("f8")@x[:c].astype("f8")).astype("f4")
            y=torch.nn.functional.linear(torch.from_numpy(x[:c]).cuda().bfloat16()[None],torch.from_numpy(dense).cuda().bfloat16())
            expected[p,d]=y.view(torch.uint16).cpu().numpy().reshape(1024)
    oracle=a.out/"prefix.npz"
    with oracle.open("xb") as f:np.savez(f,**{f"bits{p}{d}":v for (p,d),v in expected.items()},
                                         **{f"cpu{p}{d}":v for (p,d),v in cpu.items()})
    name=name_for(0,28,"input")
    for label,stages in (("suffix",[0,1,2]),("hole",[0,2,3]),("base",[1,2,3]),("corrupt",[0,1,2,3])):
        folder=a.out/"fixtures"/label;folder.mkdir(parents=True)
        for i in stages:
            src=a.pack/f"{name}.{i}";dst=folder/src.name
            require(sha256_file(src)==m["matrices"][name]["sha"][i],"original stage")
            shutil.copyfile(src,dst)
            if label=="corrupt" and i==2:
                with dst.open("r+b") as f:f.seek(120);one=f.read(1);f.seek(120);f.write(bytes([one[0]^1]))
    print(sha256_file(oracle),flush=True)

def audit(root,pin):
    path=root/"prefix.npz";require(sha256_file(path)==pin,"prefix oracle");extents={};maxrel=0
    with np.load(path,allow_pickle=False) as z:
        for label,_pack,p,requested,actual in CASES:
            d=root/label;out=d/"out.bin";log=(d/"run.log").read_text();rc=int((d/"exit.txt").read_text())
            require("GXPROBE 335544320 209715200 2" in log,"uncapped test")
            if not actual:
                reason="stage open" if label=="base" else "stage digest"
                require(rc==3 and reason in log and out.stat().st_size==0,"unsafe invalid-stage handling");continue
            file,body=projection_bill("input" if p==0 else "output",actual)
            require(rc==0 and (d/"io.txt").read_text().split()==list(map(str,[0,28,p,requested,actual,file,body])),"prefix bill")
            y=np.fromfile(out,"<u2");require(np.array_equal(y,z[f"bits{p}{actual}"]),"wrong prefix result")
            cpu=z[f"cpu{p}{actual}"].astype("f8");gpu=(y.astype("u4")<<16).view("f4")
            rel=float(np.linalg.norm(cpu-gpu)/np.linalg.norm(cpu));require(rel<=.004,"not close to independent NumPy dot")
            maxrel=max(rel,maxrel);extents[label]=file
    return dict(prefix_oracle=pin,cases=len(CASES),actual_file_bytes=extents,max_relative_to_unrounded_numpy=maxrel)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("prepare")
    for k in ("assets","index","manifest","pack","x","out"):q.add_argument(k,type=Path)
    q=sub.add_parser("audit");q.add_argument("root",type=Path);q.add_argument("pin")
    a=p.parse_args()
    if a.mode=="prepare":prepare(a)
    else:print(json.dumps(audit(a.root,a.pin),sort_keys=True,allow_nan=False))
