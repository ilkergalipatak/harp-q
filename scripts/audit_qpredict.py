"""Verify immutable worker chain and replay energy gates without a checkpoint or GPU."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.qpredict import price,PANEL_SEAL,PINS,summarize,page_runs
from q_gate_stripes import GPU

LAYOUT="c9fe56283fbf3694fe08b1d228bb0958dbac38bb40143bd20212b6c371aaf7a8"
SELECTION=("gate","moment","predict")


def audit(root,pins,with_plans=False):
    def read(path,pin,limit=1<<20):
        return json.loads(bound_bytes(path,pin,limit))
    def worker(mode,arm,pin):
        rec=read(root/(mode+"-"+arm)/"result.json",pin)
        if (rec["panel"]!=PINS[arm] or rec["mode"]!=mode or rec["arm"]!=arm or
                rec["gpu"]!=GPU or rec["layout"]!=LAYOUT or rec["physical_sparse"] is not False or
                len(set(rec["ctx"]["projections"]))!=18 or rec["ctx"]["bytes"]!=252706816):
            raise ValueError("mismatched worker")
        verify_admission(GPU,rec["idle"])
        return rec
    seal=read(root/"panels/seal.json",PANEL_SEAL)
    if {k:v["file"] for k,v in seal["panels"].items()}!=PINS:raise ValueError("wrong text panels")
    mem,cold,k=price(4096,14336,32)
    fit=worker("fit","fit",pins[0])
    worker("capture","fit",fit["capture"])
    if fit["bytes"]!=mem:raise ValueError("model cost")
    if with_plans and (sha256_file(root/"fit-fit/model.bin")!=fit["model"] or
                       sha256_file(root/"fit-fit/controls.npz")!=fit["controls"]):
        raise ValueError("wrong model or controls")
    results={};plans={}
    for arm,pin in zip(("wiki","play"),pins[1:],strict=True):
        score=worker("score",arm,pin)
        ch=worker("choose",arm,score["choices"])
        cap=worker("capture",arm,score["capture"])
        if (score["capture"]!=ch["capture"] or score["ctx"]!=ch["ctx"] or ch["ctx"]!=cap["ctx"] or
                cap["ctx"]!=fit["ctx"] or ch["model"]!=fit["model"] or ch["controls"]!=fit["controls"] or
                (ch["cold"],ch["warm"])!=(cold,k) or set(ch["choices"])!=set(SELECTION)):
            raise ValueError("not paired")
        raw=read(root/("score-"+arm)/"ledger.json",score["ledger"])
        if any(np.shape(v)!=(64,4) for v in raw.values()):raise ValueError("incomplete heldout")
        g=summarize(raw)
        if g!=score["grade"]:raise ValueError("different grade")
        clock={}
        for n in ("1","64"):
            clock[n]={}
            for method in SELECTION:
                a=np.asarray(ch["selector_us"][n][method])
                if a.shape!=(4,2) or not np.isfinite(a).all() or a.min()<=0:raise ValueError("invalid clock")
                clock[n][method]=np.median(a,axis=0).tolist()
        draws=np.random.default_rng(620364).integers(0,64,size=(10000,64))
        pred=np.asarray(raw["predict"]);moment=np.asarray(raw["moment"])
        ci=(pred[:,1]-moment[:,1])[draws].sum(1)/pred[:,0][draws].sum(1)
        results[arm]=dict(**g,clock_us=clock,conditional_advantage95=np.quantile(ci,[.025,.975]).tolist(),
                          warm_advance=bool(g["pass_warm"] and
                          all(g[t]["predict"]>g[t]["moment"] for t in ("hidden","down"))))
        if with_plans:
            stats={}
            for method in SELECTION:
                size=64*64*k*2
                data=bound_bytes(root/("choose-"+arm)/(method+".u16"),ch["choices"][method],size)
                ix=np.frombuffer(data,"<u2").reshape(64,64,k)
                stats[method]=page_runs(ix)
                if method=="predict":stats["cold"]=page_runs(ix[:,:,:cold])
            plans[arm]=stats
    return dict(results=results,model=fit["model"],bytes=mem,cold=cold,warm=k,plans=plans)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    p.add_argument("pins",nargs=3);p.add_argument("--verify-plans",action="store_true")
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins,a.verify_plans),sort_keys=True,allow_nan=False))
