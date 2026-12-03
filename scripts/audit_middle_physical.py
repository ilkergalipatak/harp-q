"""Read-only CPU audit; reconstruct expected reads without using the serving engine."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from middle_physical_schedule import requests
from physical_gate_index import parse_index


def read(path,pin):
    data=Path(path).read_bytes()
    if sha256(data).hexdigest()!=pin:raise ValueError(f"changed {path}")
    return json.loads(data)


def audit(pins):
    assert len(pins)==2
    banks=read("banks.json","d7dfddcf424315deab74b6c5c93864b8e502cbb5066a2548ea21ff9653b3762d")
    rows=read("../../census.json","19c4033aa9f5cc26dfb065e00972014fc08e7ea3115210e2d9174c725689eab0")["records"]
    mask=set(read("../budget.json","74dd715a90b38d03c70cf2e288520ab240a900fb59e05438b8e39465ad67b54c")["dual"]["group_ids"])
    slots=set(read("../../frontier.json","a27c66343483f89bb53d97be8b4ad0dbc260aa26eeb76aa92040169cccefe52d")["static_high_groups"])
    forecast=read("../disk.json","698d8dcd89aecf00830628cc55b1e135d53bf756f1d971549690ca36178b7394")["dual"]
    prior=read("../language-dual.json","fdcaf330474626b964af2e7165d1033ab80a23828e1895961e206a957104bdf1")
    assert sha256(Path("../language-dual.npy").read_bytes()).hexdigest()==prior["sha"]
    reference=np.load("../language-dual.npy",allow_pickle=False)[0]
    arms={};result={}
    for arm,pin in zip(("split","flat"),pins,strict=True):
        live=read(f"live-{arm}.json",pin);arms[arm]=live
        assert live["arm"]==arm and live["gpu"]==prior["gpu"] and live["input"]==prior["input"] and live["row"]==0
        assert 0<live["gpu_peak"]<=4<<30 and 0<live["host_peak"]<=4<<30
        events=dict(l.split() for l in live["events"].splitlines()); assert events["oom"]==events["oom_kill"]=="0"
        src=banks[arm];assert sorted(live["opened"])==sorted(["common.pack",*(n for n in src["files"] if n.endswith(".pack"))])
        raw=(Path(arm)/"index.bin").read_bytes();assert sha256(raw).hexdigest()==src["index"]
        sizes={int(n.split(".")[0]):v[0] for n,v in src["files"].items() if n!="index.bin"}
        ix=parse_index(raw,sizes);assert len(ix)==(1120 if arm=="split" else 449)
        for (k,s),(_,n,d) in ix.items():
            stage=0 if s==4 else s
            assert n==rows[k]["lengths"][stage] and d.hex()==rows[k]["wire"][stage]
        assert src["total"]<=forecast["cap"] and live["startup"]==182312960
        trace=read(f"trace-{arm}.json",live["trace"]);expected=[];hits=[];target=common=guest=0
        assert len(live["matrices"])==128 and len(live["steps"])==9
        for j,step in enumerate(live["steps"]):
            group=[[j,-1,-1,0,len(raw)]]
            for k in range(448):
                stages=requests(arm,k,j,k in mask,k in slots)
                for s in stages:
                    o,n,_=ix[k,s];group.append([j,k,s,o,n])
                if 4<=j<=6:
                    if arm=="split" and k//14%2==0:hits.append([j,k,2,983040])
                    if arm=="flat" and k in slots:hits.append([j,k,3,3735552 if k//14%2 else 4718592])
            expected.extend(group)
            held=(220200960 if arm=="split" else 219807744) if 3<=j<=6 else 0
            assert (step["j"],step["held"],step["gate"])==(j,held,sum(q[-1] for q in group))
            assert step["common"]==(597491712 if j else 2071461888)
            assert step["guest"]>=step["gate"]+step["common"] and len(step["local"])==64
            common+=step["common"];target+=step["gate"];guest+=step["guest"]
        assert trace==dict(reads=expected,hits=hits)
        assert common==6851395584 and target+common==forecast["flat_request" if arm=="flat" else "progressive_request"]
        gap=max(abs(np.array([s["loss"] for s in live["steps"]])-reference));assert gap<.004
        result[arm]=dict(target=target,common=common,whole=target+common,guest=guest,
                         extents=len(expected),warm_hits=len(hits),peak_slot_bytes=max(s["held"] for s in live["steps"]),
                         final_slot_bytes=held,logical_disk=src["total"],
                         allocated_file_blocks=src["allocated"],gpu_reserved=live["gpu_peak"],host_peak=live["host_peak"],
                         max_abs_nll=float(gap),index_bytes=len(raw)*9)
    a,b=arms.values();assert a["scope"]!=b["scope"] and a["matrices"]==b["matrices"]
    assert set(a["matrices"])=={f"{j}:{i}:{r}" for j in (0,3) for i in range(32) for r in (0,1)}
    for x,y in zip(a["steps"],b["steps"],strict=True):
        assert all(x[k]==y[k] for k in ("local","scores","kv","top","loss"))
    return dict(arms=result,matched_fp32_matrices=128,matched_gate_up_outputs=576,
                matched_full_scores=9,matched_kv=9,whole_saving=1-result["split"]["whole"]/result["flat"]["whole"])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require assertions")
    print(json.dumps(audit(sys.argv[1:]),sort_keys=True,allow_nan=False))
