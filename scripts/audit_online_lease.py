"""Independently map the revealed grants to actual aligned reads and identical GPU outputs."""
from hashlib import sha256
import json
from itertools import product
import os
from pathlib import Path
from random import Random
from statistics import median

from online_middle_lease import edge_walk, GRANTS
from price_online_lease import catalog, checked, demand, PLAN, COMMON, COLD_EXTRA


def audit():
    out=Path(os.environ["OUT"])
    proof=json.loads((out/"commitment.json").read_bytes());draw=json.loads((out/"draw.json").read_bytes())
    assert proof["source"]==draw["source"]==sha256((out/"source.sha256").read_bytes()).hexdigest()
    assert sha256(draw["seed"].encode("ascii")).hexdigest()==proof["draw"]
    rng=Random(draw["seed"]);path=edge_walk(rng);order=["split","seekable"];rng.shuffle(order)
    assert list(path)==draw["grants"] and order==draw["order"] and set(zip(path,path[1:]))==set(product(GRANTS,repeat=2))
    quote=json.loads((out/"quote.json").read_bytes())
    fixed=set(checked("../budget.json", PLAN)["dual"]["group_ids"])
    actual={};rows={};summary={}
    for ai,arm in enumerate(("split","seekable")):
        v=checked(out/f"live-{arm}.json",draw["receipts"][arm]);actual[arm]=v
        assert v["arm"]==arm and v["row"]==1 and v["startup"]==182312960 and 0<v["host"]<=4<<30 and 0<v["gpu_peak"]<=4<<30
        ev=dict(l.split() for l in v["events"].splitlines());assert ev["oom"]==ev["oom_kill"]=="0"
        assert sorted(v["opened"])==sorted(["common.pack",*(p.name for p in Path(arm).glob("*.pack"))])
        tr=checked(out/f"trace-{arm}.json",v["trace"]);ixlen,ix=catalog(arm)
        last=0;slots=set();times=[];total=guest=reads=0;leases=[]
        for j,(cap,step,trace) in enumerate(zip(path,v["steps"],tr,strict=True)):
            assert (step["j"],step["cap"])==(j,cap) and step["ns"]>0
            desired=set(quote["slots"][arm][str(cap)]);keep=slots&desired;ad=step["admission"]
            assert [ad[x] for x in ("kept","evict","fill")]==list(map(sorted,(keep,slots-desired,desired-slots)))
            def size(k):return 983040 if arm=="split" else 4718592 if k//14%2==0 else 3735552
            assert ad["released"]==sum(map(size,slots-desired))<=ad["allocated_before"]-ad["allocated_after"]
            assert step["held"]==sum(map(size,desired))<=cap<<20
            hits=[[k,2 if arm=="split" else 3,size(k)] for k in sorted(keep)]
            ext=[[-1,-1,0,ixlen]]
            for k in range(448):
                for s in demand(arm,k,bool(cap),k in keep,k in fixed):
                    offset,n,_=ix[k,s];ext.append([k,s,offset,n])
            assert trace==dict(extents=ext,hits=hits)
            g=sum(e[-1] for e in ext)
            c=COMMON+(0 if j else COLD_EXTRA)
            assert g==step["gate"] and c==step["common"] and step["guest"]>=g+c
            assert g+COMMON==quote["edges"][f"{last}/{cap}"][ai]
            times.append(step["ns"]);total+=g+c;guest+=step["guest"];reads+=len(ext)
            leases.append([len(keep),len(slots-desired),len(desired-slots)])
            last=cap;slots=desired
        rows[arm]=times
        summary[arm]=dict(whole=total,guest=guest,gate_extents=reads,leases=leases,host_peak=v["host"],
                          reserved_gpu=v["gpu_peak"],prefill_ms=times[0]/1e6,decode_ms=[x/1e6 for x in times[1:]],
                          decode_sum_ms=sum(times[1:])/1e6,decode_median_ms=median(times[1:])/1e6)
    a,b=actual.values()
    assert a["scope"]!=b["scope"] and a["gpu"]==b["gpu"] and a["input"]==b["input"]
    for x,y in zip(a["steps"],b["steps"],strict=True):
        assert all(x[k]==y[k] for k in ("kv","scores","loss","j","cap"))
    sa,sb=summary.values()
    return dict(order=order,path=path,arms=summary,score_kv_matches=len(path),weight_saving=1-sa["whole"]/sb["whole"],
                paired_decode_ratio_median=median(x/y for x,y in zip(rows["split"][1:],rows["seekable"][1:],strict=True)),
                decode_sum_ratio=sa["decode_sum_ms"]/sb["decode_sum_ms"],any_length_bounds=quote["any_length_bounds"],
                ten_call_savings=quote["ten_call_savings"],sequences=quote["sequences"])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    print(json.dumps(audit(),sort_keys=True,allow_nan=False))
