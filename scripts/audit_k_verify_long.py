"""Compare every long request to the identically placed, independently verified K scores."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_anchor_wire import read_score_rows
from audit_k_aux_memory import MANIFEST
from audit_k_fused import GPU,bounded,need,sha256_file,validate_step,verify_admission
from launch_k_verify import long_choice

PREVIOUS="c981dd9644c6b3f0678156adc8f180b275f3c1b99871660bd73a06f2bac0951b"


def audit(root,prior,manifest,pair_digest,overlap_digest):
    first=bounded(root/"pairs.json",pair_digest);second=bounded(root/"overlap.json",overlap_digest)
    need(second["primary"]==pair_digest,"wrong gate")
    base,arm=long_choice(first,second);previous=bounded(prior/"long-audit.json",PREVIOUS)
    index=bounded(manifest,MANIFEST)["index"];out={};log=[];groups=set()
    for g in (2,4):
        name=f"long-{g}";old_name=f"long-g{g}-fused";p=root/"out"/name
        log.extend(["START "+name,"DONE "+name])
        r=json.loads((p/"run.json").read_bytes());verify_admission(GPU,r["idle"])
        prev=bounded(prior/"out"/old_name/"run.json",previous["cases"][old_name]["raw"])
        need(all(r[k]==prev[k] for k in ("mode","seal","cert","gpu","cal","gib","row","extra","empty",
                   "slots","storage","aux","rows","scores")),"wrong model, scores or layout")
        a=read_score_rows(p/"scores.npy",r["scores"],32)
        need(a.shape==(32,32000) and len(r["steps"])==32 and r["pid"]>0 and r["setup_ns"]>0
             and r["scope"].endswith(".scope") and r["scope"] not in groups,"short or reused request")
        groups.add(r["scope"]);miss=[n for n,*_ in prev["steps"][0]["traffic"] if n not in prev["slots"]]
        sizes=[size for n in miss for size in index[n]["size"]];bills=[]
        for i,(t,b) in enumerate(zip(r["steps"],prev["steps"],strict=True)):
            bill=validate_step(t,b,"fused",i==0,first["kernel"]);bills.append(bill)
            s=t["scope"];need(s["arm"]==arm and int(a[i].argmax())==t["token"],"wrong result or path")
            if base=="chunks":
                need(s["verify"]==dict(admitted=len(sizes),digest_bytes=32*sum((v+1048575)//1048576 for v in sizes),
                                       checked=i*len(sizes),checked_bytes=i*sum(sizes)),"invalid repeat verification")
            else:need("verify" not in s,"unexpected verifier")
            if arm=="ahead":
                q=s["ahead"];names=miss if i else []
                need(q["names"]==names and q["jobs"]==len(names) and
                     0<=q["hidden_ns"]<=q["work_ns"]<=t["ns"] and q["wait_ns"]<=t["ns"] and
                     q["peak_bundle"]==max((v[3] for v in prev["steps"][0]["traffic"] if v[0] in names),default=0),
                     "invalid lookahead")
            else:need("ahead" not in s,"unexpected lookahead")
        env=[r["initial"],*(s["scope"] for s in r["steps"])]
        strict=all(t["limit"]==g*2**30 and t["peak"]<=t["limit"] and t["swap"]==0 and
                   not t["events"]["oom"] and not t["events"]["oom_kill"] for t in env)
        ts=np.array([s["ns"] for s in r["steps"][1:]])/1e6
        out[g]=dict(raw=sha256_file(p/"run.json"),scores=r["scores"],peak=env[-1]["peak"],
                    events=env[-1]["events"]["max"],warm_file=bills[1][0],warm_h2d=bills[1][1],
                    mean_ms=float(ts.mean()),p50_ms=float(np.median(ts)),p95_ms=float(np.quantile(ts,.95)),
                    first_ms=r["steps"][0]["ns"]/1e6,strict=strict,exact_io=all(b[2]==0 for b in bills[1:]))
    need((root/"long.log").read_text().splitlines()==log,"wrong series")
    return dict(base=base,arm=arm,cases=out,passed=all(s["strict"] and s["exact_io"] for s in out.values()),
                primary=pair_digest,overlap=overlap_digest,external_timing=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("root","prior","manifest"):p.add_argument(n,type=Path)
    p.add_argument("pairs_sha");p.add_argument("overlap_sha");a=p.parse_args()
    print(json.dumps(audit(a.root,a.prior,a.manifest,a.pairs_sha,a.overlap_sha),sort_keys=True,allow_nan=False))
