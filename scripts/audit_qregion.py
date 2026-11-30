"""Reprice every token plan, verify all FFN outputs, and score the preregistered endpoint."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.qregion import MODES,RegionState
from qleaf_io_clock import GPU,PROOF


def audit(root,pins):
    report={}
    trace=json.loads(bound_bytes(root/"trace.json","589f3f9078f679abe48a5b05d69643189d9a6584feb06bf42c20f275c08885a7",65536))
    for key,dp,pp in zip(("wiki","play"),pins[::2],pins[1::2],strict=True):
        def data(mode,pin,path):
            d=root/(mode+"-"+key);r=json.loads(bound_bytes(d/"result.json",pin,65536))
            if (r["arm"],r["mode"],r["proof"],r["gpu"])!=(key,mode,PROOF,GPU):raise ValueError("wrong worker")
            verify_admission(GPU,r["idle"])
            with np.load(BytesIO(bound_bytes(d/path,r["archive"],5<<20)),allow_pickle=False) as f:
                return r,{k:f[k] for k in f.files}
        dr,d=data("dense",dp,"proof.npz");pr,p=data("physical",pp,"physical.npz")
        if (dr["hidden"]!=pr["hidden"] or not pr["direct"] or not pr["pinned"] or pr["parent_count"]!=112
                or pr["resident_budgets"]!=[4<<20,10<<20] or pr["scratch"]!=1<<20 or pr["h2d"]!=924*4096 or
                pr["fields"]!=["wall_ns","fetch_ns","file","calls","hits","checked","kept","band"]):
            raise ValueError("wrong memory or transfer contract")
        if d["plans"].shape!=(128,924) or not np.array_equal(d["plans"],p["plans"]):raise ValueError("choices changed")
        y,ref=(v["outputs"].astype("f8") for v in (p,d))
        if y.shape!=(128,4096) or ref.shape!=y.shape or not np.allclose(y,ref,atol=2e-5,rtol=2e-4):
            raise ValueError("FFN oracle failed")
        err=y-ref;rel=np.linalg.norm(err,axis=1)/np.linalg.norm(ref,axis=1)
        if rel.max()>2e-4:raise ValueError("relative mismatch")
        bills=p["bills"]
        if bills.shape!=(8,2,6,3,16,8) or bills.dtype!=np.int64 or (bills<0).any():raise ValueError("bad clock")
        shape={}
        for ci,mib in enumerate((4,10)):
            stat={};times={}
            for ai,mode in enumerate(MODES):
                a=bills[:,ci,:,ai]
                for j,seq in enumerate(p["plans"].reshape(8,16,-1)):
                    state=RegionState(mode,256*mib);trusted=set()
                    for i,ids in enumerate(seq):
                        plan=state.plan(ids);state.commit(plan)
                        n=len(set(map(int,ids))-trusted)
                        trusted.update(map(int,ids[state.resident[ids//16]]))
                        expected=[sum(b-a for a,b in plan.spans)*65536,len(plan.spans),plan.hits,n,
                                  int(state.resident.sum())*16,plan.band]
                        if not np.all(a[j,:,i,2:]==expected):raise ValueError("file/cache ledger changed")
                if np.any(a[:,:,:,0]<a[:,:,:,1]) or not np.all(a[:,:,:,1]>0):raise ValueError("bad timed interval")
                warm=a[:,:,1:];wall=warm[:,:,:,0]/1e6;times[mode]=wall
                st=dict(mean_ms=wall.mean(),p50_ms=np.median(wall),p95_ms=np.quantile(wall,.95),
                        first_ms=a[:,:,0,0].mean()/1e6,fetch_ms=warm[:,:,:,1].mean()/1e6,
                        file_per_token=warm[:,:,:,2].mean(),calls=warm[:,:,:,3].mean(),hits=warm[:,:,:,4].mean()/924)
                st["amp_selected"]=st["file_per_token"]/pr["h2d"]
                st["amp_misses"]=st["file_per_token"]/((924-warm[:,:,:,4].mean())*4096)
                stat[mode]=st
            rng=np.random.default_rng(620377).integers(0,8,(10000,8))
            pair={n:np.quantile(times["demand"].mean((1,2))[rng].mean(1)/times[n].mean((1,2))[rng].mean(1),
                                 [.025,.975]).tolist() for n in ("scan","seqcache")}
            s=stat["demand"]
            passed=(s["amp_selected"]<=1.2 and s["mean_ms"]<=.9*stat["scan"]["mean_ms"] and
                    s["mean_ms"]<=.95*stat["seqcache"]["mean_ms"] and
                    s["p95_ms"]<=1.05*min(stat[n]["p95_ms"] for n in ("scan","seqcache")))
            shape[mib]=dict(arms=stat,passed=bool(passed),warm_ratio_ci95=pair)
        report[key]=dict(budgets=shape,max_abs=float(np.abs(err).max()),max_rel=float(rel.max()))
    return dict(panels=report,trace=trace)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs=4)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),sort_keys=True,allow_nan=False))
