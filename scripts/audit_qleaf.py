"""Portable replay of the physical demand path against an independent dense W6 witness."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.qleaf import grade,SEAL,PINS,costs
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from q_gate_stripes import GPU
from audit_qpredict import LAYOUT


def audit(root,pins):
    def read(p,h):return json.loads(bound_bytes(p,h,1<<20))
    def worker(mode,arm,pin):
        r=read(root/(mode+"-"+arm)/"result.json",pin)
        if (r["mode"]!=mode or r["arm"]!=arm or r["panel"]!=PINS[arm] or r["layout"]!=LAYOUT or
                r["ctx"]["bytes"]!=252706816 or len(set(r["ctx"]["projections"]))!=18 or r["gpu"]!=GPU):
            raise ValueError("wrong Mistral path")
        verify_admission(GPU,r["idle"])
        return r
    seal=read(root/"panels/seal.json",SEAL)
    if {k:v["file"] for k,v in seal["panels"].items()}!=PINS:raise ValueError("different texts")
    fit=worker("fit","fit",pins[0]);worker("capture","fit",fit["capture"])
    if fit["bytes"]!=costs(14336)[0] or len(set(fit["static"]))!=924:raise ValueError("wrong fit")
    result={}
    for k,score_sha,actual_sha in zip(("wiki","play"),pins[1:3],pins[3:],strict=True):
        s=worker("score",k,score_sha);r=worker("read",k,actual_sha)
        ch=worker("choose",k,s["choices"]);cap=worker("capture",k,s["capture"])
        if (s["choices"]!=r["choices"] or s["capture"]!=r["capture"] or ch["capture"]!=s["capture"] or
                s["fit"]!=pins[0] or r["fit"]!=pins[0] or r["catalog"]!=fit["catalog"] or
                not all(w["ctx"]==fit["ctx"] for w in (r,s,ch,cap)) or r["parent_count"]!=112 or
                r["direct"] is not True or r["pinned"] is not True or r["all_w6_up_visible"] is not False):
            raise ValueError("not matched gated physical run")
        rows=read(root/("score-"+k)/"ledger.json",s["ledger"]);g=grade(rows)
        if g!=s["grade"] or not g["passed"]:raise ValueError("invalid primary gate")
        draws=np.random.default_rng(620374).integers(0,64,size=(10000,64))
        warm,st=(np.asarray(rows[n]) for n in ("warm","static"))
        diff=(warm[:,1]-st[:,1])[draws].sum(1)/warm[:,0][draws].sum(1)
        for i,t in zip(range(0,64,8),r["rows"],strict=True):
            if (t["window"]!=i or t["position"]!=63 or t["selected"]!=924 or
                    t["file_bytes"]!=924*4096 or t["h2d"]!=924*4096 or
                    not 1<=t["extents"]<=924 or t["read_check_ns"]<=0):
                raise ValueError("wrong physical page accounting")
        def load(d,n,h):
            return np.frombuffer(bound_bytes(root/(d+"-"+k)/n,h,8*4096*4),"<f4").reshape(8,4096)
        actual=load("read","actual.f32",r["output"]);ref=load("score","witness.f32",s["reference"])
        err=actual.astype("f8")-ref
        rel=np.linalg.norm(err,axis=1)/np.linalg.norm(ref.astype("f8"),axis=1)
        if not np.allclose(actual,ref,rtol=2e-4,atol=2e-5) or max(rel)>2e-4:raise ValueError("wrong FFN output")
        result[k]=dict(**g,gap95=np.quantile(diff,[.025,.975]).tolist(),max_abs=np.abs(err).max(),
                       max_rel=rel.max(),positions=8,h2d_per_token=924*4096,
                       extents_mean=np.mean([v["extents"] for v in r["rows"]]),
                       read_check_ms_median=np.median([v["read_check_ns"] for v in r["rows"]])/1e6)
    return dict(results=result,catalog=fit["catalog"],page_file=fit["page_file"],table_size=fit["bytes"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs=5)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),sort_keys=True,allow_nan=False))
