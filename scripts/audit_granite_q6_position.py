"""Supplemental Q6_K position and placement checks; no independent panel or model weights."""
import argparse,json,math
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_q4 import quality
from audit_granite_rtn_mixed import PINFILE
from audit_granite_selected import data
from granite_q4_control import EXE,INPUTS,RECORD
from harpq.granite_pressure import position_excess
from harpq.granite_progressive import quality_delta
from harpq.integrity import sha256_file

PRIMARY="a7b02c235c25ac117058c75addb2f78bfa55f48e7dbe1fc28b6e532e5d9166e0"
FIXED="4132d81dd51cc71c5ee511e6670d94e40e5aa44c564abe3343cb339d88a68b8a"
ALL_GPU="a95ccc95fc7f0891a63a157ed1c27054c9ce4a795989e94e129256de6b955c8f"


def audit(root):
    primary=quality(root,recipe="q6",score_pin=PRIMARY,fixed_pin=FIXED)
    d=root/"all-gpu";alt=read(d/"result.json",ALL_GPU);pr=root.parent.parent
    require((alt["gpu"],alt["exe"],alt["layers"],alt["inputs"],alt["panels"],alt["seal"])==
            (GPU,EXE,25,INPUTS,[DEV,GROUP_DEV],primary["seal"]),"unverified full offload")
    control=read(root/"quality/result.json",PRIMARY)
    desc={}
    for k,h in (("A","db5e1c0957be15aac6cf34b4c188a60196ccd0a8dc639eaac46b48cf507ac0c6"),
                ("B","c6a2f41f0437a2eded4b987a1ff54c7362f0f1997c4c2579435a84a108353d57")):
        f=d/(k+".bin");require(alt[k]==sha256_file(f)==control[k],"placement changed a target, prediction or loss")
        c=np.fromfile(f,RECORD).reshape(64,64);m=pr/"rtn-mixed-v1"/("dynamic-"+k)
        record=read(m/"result.json",h)
        with data(m/"quality.npz",record["quality"]) as v:desc[k]=position_excess(c["loss"],v["loss"])
    require(sha256_file(d/"fixed.bin")==alt["fixed"],"unsealed full-offload scores")
    a,b=[np.fromfile(root/f/"fixed.bin","<f4").reshape(14,49152) for f in ("quality","all-gpu")]
    require(np.isfinite(b).all(),"nonfinite full-offload scores")
    return dict(primary=PRIMARY,other=ALL_GPU,panels=desc,identical_target_records=8192,
                equivalent=primary["equivalent"],same_top1=int((a.argmax(1)==b.argmax(1)).sum()),
                same_fixed_bits=int((a.view("<u4")==b.view("<u4")).sum()),
                max_abs_logit_delta=float(np.abs(a.astype("f8")-b).max()))


def policies(root):
    pr=root.parent.parent
    require(sha256_file(PINFILE)=="b441b9c75fabdec87bff1760c30567cec88fe55185fbe01273797105980abda2","mixed ledger")
    pins={p:h for h,p in (line.split() for line in PINFILE.read_text().splitlines())}
    original=read(pr/"rtn-mixed-v1/audit.json","74867c1d44184e308228614516311e41fb0912ac07a3f1fecc3461bc05757abc")
    require(original["physical"]["dynamic"]==original["physical"]["static"],"not the equal-byte comparison")
    out={}
    for k,pin in (("A",DEV),("B",GROUP_DEV)):
        vals={}
        for arm in ("dynamic","static","w6"):
            f=f"rtn-mixed-v1/{arm}-{k}/result.json";r=read(pr/f,pins[f])
            require((r["arm"],r["panel"],r["gpu"],r["mode"])==(arm,pin,GPU,"quality"),"not paired")
            with data((pr/f).parent/"quality.npz",r["quality"]) as z:vals[arm]=z["loss"]
        out[k]={}
        for arm in ("static","w6"):
            dyn,ctrl=vals["dynamic"],vals[arm]
            reproduced=quality_delta(dyn,ctrl,64);saved=original["panels"][k]["dynamic_vs"][arm]
            require(all(reproduced[key]==saved[key] for key in ("pass_1pct","window_wins")) and
                    all(math.isclose(reproduced[key],saved[key],rel_tol=1.e-15) for key in ("ratio","upper95_ratio")),
                    "primary not reproduced")
            out[k][arm]=dict(excess=position_excess(ctrl,dyn),suffix_dynamic_vs_control=
                             quality_delta(dyn[:,1:],ctrl[:,1:],64,positions=63))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    p.add_argument("--policies",action="store_true");a=p.parse_args()
    print(json.dumps((policies if a.policies else audit)(a.root),sort_keys=True,allow_nan=False))
