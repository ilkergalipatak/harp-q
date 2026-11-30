"""Replay full vocabulary, per-layer router sets, disk/H2D accounting and WikiText quality."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from harpq.granite_progressive import verify_traffic, quality_delta
from harpq.integrity import sha256_file

SEAL="3ab7a5a0608053574f1749e59f9a8c80a81a4536a199fb130732180f838a9bcd"
PANEL="574e40c3b88df674e053c6ff3ba8d4f6fc63b478b1d436725ae0de2cf0410114"
ORIGINAL="b839755d5a4f3eb2cb74df042fb5cfee26c04a8ae449a961df0cc7af396d0aed"
PROOFS=("4eff2d229f2bc9e56d94c0679cdf39158887d72ad4eb15e86ce5e6982ede02f9",
        "aaa7353d2953efefbf5e280d623de52995190a03176752270248b462ee3efa4d")
ARMS=("dense-0","stream-2","dense-2","stream-3","dense-3")


def audit(root,original,pins):
    reference=read(original/"result.json",ORIGINAL)
    targets=np.asarray(read(root/"panel.json",PANEL)["rows"])[:,1:]
    for file,pin in zip(("pack","base-pair"),PROOFS):
        proof=read(root/(file+"-proof.json"),pin)
        require(proof["seal"]==SEAL and proof["gpu"]==GPU and len(proof["cells"])==8,"matrix proof")
        for j,(p,asked,got,f,h,n) in enumerate(proof["cells"]):
            require((p,asked)==(("input","output")[j//4],j%4+1)
                    and got==(asked if file=="pack" else min(asked,2)) and 0<h<f and n==(1024*(1024 if j<4 else 512)),
                    "all-prefix gate")
    r={};greedy={};loss={};pred={};route={};quality={};streams={}
    for key,pin in zip(ARMS,pins,strict=True):
        arm,d=key.split("-");depth=int(d);folder=root/key
        z=read(folder/"result.json",pin)
        require((z["backend"],z["depth"],z["gpu"],z["seal"],z["panel"])==(arm,depth,GPU,SEAL,PANEL),"run identity")
        path=folder/"greedy.npy";require(sha256_file(path)==z["greedy"],"greedy pin")
        g=np.load(path,allow_pickle=False)
        require(g.shape==(14,49152) and g.dtype==np.float32 and np.isfinite(g).all() and
                len(z["inputs"])==14 and len(z["generated"])==2 and all(len(v)==4 for v in z["generated"]),"free decode")
        r[key]=z;greedy[key]=g
        if arm=="stream":
            streams[depth]=dict(bytes=verify_traffic(z["routes"],z["io"],depth,14),
                                peak_allocated=z["greedy_peak_allocated"])
            require(z["resident_params"]==126665728 and "quality" not in z,"stream residency")
        else:
            require(z["resident_params"]==1334625280 and not z["io"],"reference residency")
            path=folder/"quality.npz";require(sha256_file(path)==z["quality"],"quality pin")
            with np.load(path,allow_pickle=False) as arr:
                x,p,t=arr["loss"],arr["pred"],arr["routes"]
            require(x.shape==p.shape==(128,64) and x.dtype==np.float64 and np.isfinite(x).all() and
                    np.min(x)>=0 and p.dtype==np.int32 and np.all((p>=0)&(p<49152)) and
                    t.dtype==np.uint8 and t.shape==(128,64,24,8) and t.max()<32 and
                    np.all(t[...,1:]>t[...,:-1]),"panel outputs")
            loss[depth]=x;pred[depth]=p;route[depth]=t
    require(all(r["dense-0"][k]==reference[y] for k,y in (("greedy","logits"),("inputs","ids"),
            ("routes","routes"),("generated","generated"))),"previous BF16 control changed")
    for d in (0,2,3):
        z=r[f"dense-{d}"];g=z["generated"]
        if d:
            other=r[f"stream-{d}"]
            require(all(z[k]==other[k] for k in ("greedy","inputs","generated","routes")) and
                    np.array_equal(greedy[f"dense-{d}"],greedy[f"stream-{d}"]),"real packet path differs")
        set_equal=np.all(route[d]==route[0],axis=-1)
        common=sum((route[d][...,k,None]==route[0]).any(-1).sum() for k in range(8))
        quality[d]=dict(ppl=float(np.exp(loss[d].mean())), nll=float(loss[d].mean()), paired=quality_delta(loss[d],loss[0]),
            target_top1=int((pred[d]==targets).sum()),same_top1_bf16=int((pred[d]==pred[0]).sum()),
            identical_top8=int(set_equal.sum()),routing_decisions=int(set_equal.size),
            mean_shared_experts=float(common/set_equal.size),exact_sets_by_layer=set_equal.sum((0,1)).tolist(),
            generated=g)
    return dict(seal=SEAL,panel=PANEL,pins=pins,targets=8192,streams=streams,quality=quality,
                w6_vs_w4=quality_delta(loss[3],loss[2]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("original",type=Path)
    p.add_argument("pins",nargs=5);a=p.parse_args()
    print(json.dumps(audit(a.root,a.original,a.pins),sort_keys=True,allow_nan=False))
