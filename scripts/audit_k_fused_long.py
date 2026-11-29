"""Verify sustained real K decode against fresh dense logits and an archived external model."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit_anchor_fence_long import LONG
from audit_anchor_wire import read_score_rows
from audit_k_fused import bounded, check_scores, need, sha256_file, validate_step, verify_admission, GPU
from audit_k_aux_memory import CAL, npfile

HOST = "ee03a9e92a62e4f74384d6692080f248708ca28820dd8af437b705fbe18ca71e"


def audit(root, cache, wire, cal, primary):
    short = bounded(root/"audit.json",primary)
    need(short["timing_signal"] and short["warm_io_exact"], "missing primary gate")
    hosts = bounded(cache/"host-audit.json",HOST)
    ids = npfile(cal,CAL)[0,15:47]
    external = bounded(wire/"audit-verified.json",LONG)["arms"]["q4-common-2"]
    q4 = read_score_rows(wire/"oracle/q4-common.npy",external["oracle"],32)
    need(q4.shape==(32,32000) and external["inputs"]==ids.tolist()
         and q4.argmax(1).tolist()==external["tokens"], "different external history")
    results, arr, log, scopes = {}, {}, [], set()
    for g,arm in ((4,"dense"),(2,"fused"),(4,"fused")):
        key=f"long-g{g}-{arm}";log.extend(["START "+key,"DONE "+key])
        p=root/"out"/key;r=json.loads((p/"run.json").read_bytes());verify_admission(GPU,r["idle"])
        prev=bounded(cache/f"host-{g}-p0"/"run.json",hosts["cases"][f"{g}-0"]["raw"])
        need(all(r[k]==prev[k] for k in ("mode","seal","cert","gpu","cal","gib","row","extra","empty",
                                          "slots","aux","storage")), "long request changed")
        need(r["rows"]==[[47,16],[32*32000,128]] and len(r["steps"])==32 and r["setup_ns"]>0 and r["pid"]>0
             and r["scope"].endswith(".scope") and r["scope"] not in scopes, "incomplete fresh long request")
        scopes.add(r["scope"])
        scores=read_score_rows(p/"scores.npy",r["scores"],32);arr[key]=scores
        need(scores.shape==(32,32000), "short score file")
        first=root/"out"/f"r0-g{g}-p0-x{arm}"
        witness=bounded(first/"run.json", short["cases"][first.name]["raw"])
        need(np.array_equal(scores[:4],npfile(first/"scores.npy",witness["scores"])), "first four steps changed")
        pred=scores.argmax(1)
        bills=[]
        for i,s in enumerate(r["steps"]):
            expected=dict(prev["steps"][min(i,1)],input=int(ids[i]),count=16 if i==0 else 1,
                          kv=(16+i)*262144,token=int(pred[i]))
            bills.append(validate_step(s,expected,arm,i==0,short["kernel"]))
        env=[r["initial"],*(s["scope"] for s in r["steps"])]
        need(all(s["limit"]==g*2**30 and s["peak"]<=s["limit"] and not s["swap"]
                 and not s["events"]["oom"] and not s["events"]["oom_kill"] for s in env),"host budget")
        times=np.array([s["ns"] for s in r["steps"][1:]],dtype="f8")/1e6
        results[key]=dict(raw=sha256_file(p/"run.json"),scores=r["scores"],file=bills[1][0],h2d=bills[1][1],
                          max_other_warm=max(b[2] for b in bills[1:]),kernel_zero_warm=sum(b[0]+b[2]==0 for b in bills[1:]),
                          kv_final=r["steps"][-1]["kv"],host_peak=env[-1]["peak"],limit_events=env[-1]["events"]["max"],
                          mean_ms=float(times.mean()),p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),
                          q4_disagree=np.flatnonzero(pred!=q4.argmax(1)).tolist(),
                          vs_dense=check_scores(scores,arr["long-g4-dense"]))
    need((root/"long.log").read_text().splitlines()==log and
         results["long-g2-fused"]["scores"]==results["long-g4-fused"]["scores"],"order or determinism")
    return dict(cases=results,traffic_passed=all(v["max_other_warm"]==0 for v in results.values()),
                external_timing=False,primary=primary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","cache","wire","cal"):p.add_argument(name,type=Path)
    p.add_argument("primary");a=p.parse_args()
    print(json.dumps(audit(a.root,a.cache,a.wire,a.cal,a.primary),sort_keys=True,allow_nan=False))
