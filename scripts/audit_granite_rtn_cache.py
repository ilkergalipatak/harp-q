"""Audit five physical placements before permitting the matched clock; no model dependency."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_selected import data
from freeze_granite_rtn_slots import freeze
from harpq.granite_cache_replay import expected_trace,clock_result
from harpq.granite_rtn_placement import replay
from harpq.granite_selected import replay_choices

CELLS=("zero","frequency2","frequency4","seeded2","seeded4")
PERIODS=("zero","frequency2","frequency4","frequency4","frequency2","zero")
SLOTS="f5ac510d959adca33b33ada0df138ac50a0ee48699b4d6c6544963dff87730e6"
MANIFEST="6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f"
DYN="dc17d5c8729d51eb8256c402580a1997c6af0a9fcb92bf04de0699efccc9fb3c"


def audit(root,pins):
    ranks=read(root/"ranks.json",SLOTS);mix=root.parent/"rtn-mixed-v1"
    require(ranks==freeze(mix/"dynamic-B"),"incorrect fit")
    d=mix/"dynamic-G";oracle=read(d/"result.json",DYN)
    inputs=np.array(oracle["inputs"]).reshape(2,7).tolist()
    z=data(d/"greedy.npy",oracle["greedy"]);hashes=[sha256(v.tobytes()).hexdigest() for v in z]
    with data(d/"witness.npz",oracle["witness"]) as f:
        ordered=f["ordered"].reshape(2,7,24,8);applied=f["applied"].reshape(2,2,7,24)
    require(z.shape==(14,49152) and all(row[4:]==gen[:3] for row,gen in zip(inputs,oracle["generated"],strict=True)),
            "incomplete oracle")
    runs=[(k,k,-1) for k in CELLS]
    if len(pins)==11:runs.extend((f"p{i}",k,i) for i,k in enumerate(PERIODS))
    result={};times=[];ref={};memory={}
    for (folder,cell,p),pin in zip(runs,pins,strict=True):
        r=read(root/folder/"result.json",pin)
        require((r["cell"],r["period"],r["gpu"],r["slots"],r["manifest"],r["inputs"])==
                (cell,p,GPU,SLOTS,MANIFEST,inputs),"mixed physical run")
        g=0 if cell=="zero" else int(cell[-1]);priority=np.asarray(ranks["frequency" if not g else cell[:-1]])
        require(len(r["witness"])==2 and r["shared"]==126665728*2 and r["host_staging"]>0,"shared/core inventory")
        rows=[]
        for q,w in enumerate(r["witness"]):
            ids=ordered[q]
            require(w["logits"]==hashes[q*7:q*7+7] and np.array_equal(w["ordered"],ids)
                    and np.array_equal(w["applied"],applied[:,q]),"oracle logits/routes differ")
            replay_choices(ids,applied[:,q],"dynamic",np.zeros((24,32),int))
            trace,per,owned=expected_trace(ids,priority,g)
            require(trace==w["io"] and np.array_equal(per[:,1],w["h2d"]) and
                    np.array_equal(owned,w["payload"]),"actual expert/depth/tier/bytes differs")
            b=replay(ids[None],priority,g,2*g)
            require((b["file"],b["h2d"])==tuple(per.sum(0)) and
                    (b["gpu_peak"],b["ram_peak"])==tuple(owned),"aggregate forecast disagrees")
            rows.append(dict(**b,step=per.tolist()))
        ms=r["memory"];require({(m["repeat"],m["request"]) for m in ms}==
                    {(rep,q) for rep in (range(-1,4) if p>=0 else [-1]) for q in (0,1)}
                    and len(ms)==(10 if p>=0 else 2),"missing memory readings")
        for m in ms:
            require(m["kv"]>0 and m["peak_reserved"]>=m["peak_cuda"]>=r["shared"]+m["kv"]+
                    rows[m["request"]]["gpu_peak"] and len(m["kernel_read_bytes"])==7,"invalid peak evidence")
        memory[folder]=dict(shared=r["shared"],staging=r["host_staging"],kv=ms[0]["kv"],
            cuda=max(m["peak_cuda"] for m in ms),reserved=max(m["peak_reserved"] for m in ms),
            rss=r["rss_peak"],cgroup=r["cgroup_peak"],
            proc_minus_framed=[[sum(m["kernel_read_bytes"])-rows[m["request"]]["file"],m["request"]] for m in ms])
        if p==-1:
            require(not r["ns"],"qualification clock");result[cell]=rows;ref[cell]=r["witness"]
        else:
            require(np.asarray(r["ns"]).shape==(4,2,7) and ref[cell]==r["witness"],"timed path changed")
            times.append(r["ns"])
    gate=all(result["frequency"+str(g)][q][k]<min(result["zero"][q][k],result["seeded"+str(g)][q][k])
             for g in (2,4) for q in (0,1) for k in ("file","h2d"))
    report=dict(cells=result,memory=memory,traffic_pass=gate,pins=pins)
    if times:
        require(gate,"clock before passing traffic gate");report["clock"]=clock_result(times)
        report["clock_pass"]=all(c["pass"] for a in ("frequency2","frequency4") for c in report["clock"][a])
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pins",nargs="+")
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),sort_keys=True,allow_nan=False))
