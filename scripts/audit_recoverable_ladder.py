"""Recompute the real A ladder, independent decision and storage bills inside WSL."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit_ffn_floor import scope
from audit_recoverable_confirmation import check_native_logits, read, require, window_losses
from harpq.conditional_up import CAL_INPUT
from harpq.integrity import sha256_file as H
from harpq.recoverable_ladder import PANEL, SEAL, compare, masks, oracle, phases
from harpq.recoverable_pairs import confirm, receipt
from learned_gate_external import GGUF, TOOL

ORIGINAL = "9d78af1b4bc94ded6d80de923154b7f00bcd800750edd16d93d575b6607f5ba8"
HOLD = "05e09f0e09a2199ad134a1ec17aec94e44bc68bd176f2dc8e8a1ef4b6822ef82"
STORAGE = "1f929ffefb7ba368f9fd259be0e3f8c610cca70449a04699dfbd8d4d0c819af2"
A_RESULT = "b2c93c016177c3c9f259f004a7ac58e18cf0abb30247ef905e476968d41d684c"


def audit(study, cal_inputs, native_graph):
    h = study/"holdout"
    require(H(h/"panel.json")==PANEL and H(h/"result.json")==HOLD and
            H(study/"quality.json")==A_RESULT and H(study/"seal.json")==SEAL and
            H(native_graph/"result.json")==ORIGINAL, "different study")
    original = read(native_graph/"result.json")
    require(H(native_graph/"graph.npz")==original["output"], "unsplit reference changed")
    used = set()
    def admit(r):
        scope(r)
        require(r["scope"] not in used, "reused scoring scope")
        used.add(r["scope"])
    def native(q, inputs, pin):
        r = read(q/"result.json")
        admit(r)
        require(H(inputs)==pin==r["inputs"] and (r["tool"],r["gguf"])==(TOOL,GGUF), "reference mismatch")
        ref = window_losses(q/"q4.npz",r["output"])
        err = check_native_logits(q,np.fromfile(inputs,"<i8").reshape(64,64),r,ref)
        return ref,err
    def packed(directory, selected, pin):
        r = read(directory/"result.json")
        admit(r)
        require((r["inputs"],r["gguf"],r["lib"])==(pin,GGUF,original["lib"]), "graph mismatch")
        receipt(selected,read(directory/"reads.json"))
        require(r["tensors"].keys()==original["tensors"].keys(), "incomplete graph")
        for k,x in original["tensors"].items():
            if not k.endswith(("mlp.gate_proj","mlp.up_proj")):
                require(r["tensors"][k]==x,"other tensor changed")
        return window_losses(directory/"graph.npz",r["output"])
    plans = masks()
    ref,_ = native(study/"q4-native",cal_inputs,CAL_INPUT)
    cal_ref = ref
    result = {}
    reported = read(study/"quality.json")
    for n,mask in plans.items():
        require((study/f"{n}.bits").read_bytes()==np.packbits(mask,bitorder="little").tobytes(),"wrong mask")
        arm = packed(study/str(n),mask,CAL_INPUT)
        if n == 1904:
            base = arm
        z = compare(arm,ref)
        row = reported["rows"][str(n)]
        require(np.allclose([z["ppl"],z["point_pct"],z["upper_pct"],*z["halves"]],
                            [*row[:3],*row[3]],rtol=0,atol=1e-10) and z["within_margin"]==row[4],
                "different calibration decision")
        result[n] = z
    require(read(study/"3584/result.json")["output"]==original["output"],"full endpoint not exact")
    a,b,pins = [],[],{}
    worst = 0.
    final = read(h/"result.json")
    for j in range(4):
        inputs = h/f"inputs{j}.i64"
        pin = read(h/"panel.json")["inputs"][inputs.name]
        s,q = h/f"pack{j}",h/f"q4{j}"
        ref,err = native(q,inputs,pin)
        a.append(packed(s,plans[3024],pin))
        b.append(ref)
        worst = max(worst,err)
        for p in (q/"result.json",s/"reads.json",s/"result.json"):
            pins[str(p.relative_to(h))] = H(p)
    vote = confirm(a,b,seed=620737)
    require(pins==final["pins"] and worst==final["raw_error"] and len(used)==13,"run receipt mismatch")
    for k in ("ppl","reference_ppl","halves","point_pct","upper_pct"):
        require(np.allclose(vote[k],final[k],rtol=0,atol=1e-10),"different held result")
    require(vote["pass"]==final["passed"],"different held decision")
    require(H(study/"guest-direct.json")==STORAGE,"wrong storage replay")
    direct = read(study/"guest-direct.json")
    require(0 < direct["host_peak"] <= 4<<30 and "oom_kill 0" in direct["events"],"invalid storage scope")
    cold = {"static":2114191360,**{str(n):1174405120+n*262144 for n in plans}}
    for arm,size in cold.items():
        rows = direct["rows"][arm]
        require(len({r[4] for r in rows})==1,"warm output changed")
        for cap,(charged,preload,got,guest,_,pages) in zip((0,256<<20,512<<20),rows,strict=True):
            require(charged==preload==cap and pages==guest==size-cap and
                    got==pages-(1856 if arm=="static" else 0), "wrong guest I/O bill")
    phase = study/"phase"
    require(H(phase/"result.json")=="2570306711dfd14a96978c6dff1f5f4e459e683a2cb43716aeee81fcc3113c07",
            "different oracle result")
    rec = read(phase/"result.json")
    require(H(phase/"new/result.json")==rec["new_run"] and H(phase/"new/reads.json")==rec["new_reads"],
            "different phase run")
    second = phases()[1]
    require((phase/"1904.bits").read_bytes()==np.packbits(second,bitorder="little").tobytes(),"wrong phase")
    diag = oracle(base,packed(phase/"new",second,CAL_INPUT),cal_ref)
    require(diag["selected_new"]==rec["selected_new"],"different phase choices")
    for k in ("first","second","oracle"):
        z,row = diag[k],rec[k]
        require(np.allclose([z["ppl"],z["point_pct"],z["upper_pct"],*z["halves"]],
                            [row["ppl"],row["pct"],row["upper"],*row["halves"]],atol=1e-10,rtol=0)
                and z["within_margin"]==row["gate"],"different oracle decision")
    return dict(calibration=result,holdout=vote,phase=diag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study","cal_inputs","native_graph"):
        parser.add_argument(k,type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.study,args.cal_inputs,args.native_graph),sort_keys=True))
