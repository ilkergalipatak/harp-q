"""Independently reconcile the stronger fixed compiled source with the measured split source."""
import json
from pathlib import Path
from hashlib import sha256
import sys
from middle_seekable import accesses
from physical_gate_index import parse_index


def read(path,pin):
    raw=Path(path).read_bytes();assert sha256(raw).hexdigest()==pin
    return json.loads(raw)


def audit(seekpin,splitpin):
    seek=read("live-seekable.json",seekpin);split=read("live-split.json",splitpin)
    meta=read("seek-bank.json",seek["banks"]);quote=read("seek-quote.json",meta["quote"])
    assert seek["scope"]!=split["scope"] and all(seek[k]==split[k] for k in ("input","gpu","matrices","row","startup"))
    assert seek["arm"]=="seekable" and 0<seek["gpu_peak"]<=4<<30 and 0<seek["host_peak"]<=4<<30
    assert sorted(seek["opened"])==["0.pack","1.pack","common.pack"]
    events=dict(l.split() for l in seek["events"].splitlines());assert events["oom"]==events["oom_kill"]=="0"
    slots=set(quote["slots"]);fixed=set(read("../budget.json","74dd715a90b38d03c70cf2e288520ab240a900fb59e05438b8e39465ad67b54c")["dual"]["group_ids"])
    raw=Path("seekable/index.bin").read_bytes();assert sha256(raw).hexdigest()==meta["index"]
    index=parse_index(raw,{int(k):n for k,n in quote["packs"].items()})
    assert len(index)==679 and meta["allocated"]>=quote["logical"]
    target=common=0;reads=[];hits=[];phase={};other={}
    for j,(step,control) in enumerate(zip(seek["steps"],split["steps"],strict=True)):
        assert step["j"]==j and all(step[k]==control[k] for k in ("common","loss","local","scores","kv","top"))
        expected=[[j,-1,-1,0,len(raw)]]
        for k in range(448):
            for s in accesses(k in fixed,j,k in slots):
                o,n,_=index[k,s];expected.append([j,k,s,o,n])
            if 4<=j<=6 and k in slots:hits.append([j,k,3,3735552 if k//14%2 else 4718592])
        reads.extend(expected);assert step["gate"]==sum(e[-1] for e in expected)
        assert step["held"]==(quote["slot_bytes"] if 3<=j<=6 else 0)
        assert step["guest"]>=step["gate"]+step["common"]
        key="low" if j<3 or j>=7 else "fill" if j==3 else "warm"
        phase[key]=phase.get(key,0)+step["gate"];other[key]=other.get(key,0)+control["gate"]
        target+=step["gate"];common+=step["common"]
    assert read("trace-seekable.json",seek["trace"])==dict(reads=reads,hits=hits)
    assert common==6851395584 and target+common==quote["optimal_bill"] and quote["logical"]<=quote["cap"]
    s=sum(other.values())+common
    return dict(target=target,common=common,whole=common+target,hits=len(hits),actual_extents=len(reads),
                allocated_file_blocks=meta["allocated"],logical_disk=quote["logical"],phases=phase,split_phases=other,
                split_whole=s,split_saving=1-s/(target+common),matched_fp32_matrices=len(seek["matrices"]),
                matched_projected_outputs=9*64,matched_scores_and_kv=9)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    print(json.dumps(audit(*sys.argv[1:]),sort_keys=True,allow_nan=False))
