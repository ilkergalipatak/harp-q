"""Replay actual emissions, causality, all scores, selection and I/O at both host limits."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_qcompact import FIT,GPU,LIB,MANIFEST,MAP,PKG,archive,compare_outputs,read,require,verify_admission
from audit_qscan import LIB as QUEUE
from harpq.anchor_wire import encode_request,score_events
from harpq.lazy_experts import bound_bytes
from harpq.qresident import INDEX
from harpq.qscan import check_queue
from harpq.qsmall import admission_limits,verify_scope
from harpq.qswap import PINS

HOST="eb829cf8b136e8a9bb0b6d91c4637fd908fe5a8572888872bf6a3cc45bde7562"
PERIODS=("g4-oracle-wiki","g4-oracle-play","g2-physical-wiki","g4-physical-play","g4-physical-wiki","g2-physical-play")

def check_policy(record):
    for field,expected in dict(budget="small",placement="row",mode="scan",up_band_pages=8,threads=8).items():
        if record.get(field)!=expected:raise ValueError("wrong physical policy: "+field)

def audit(root,swap,host,ledger):
    prior=read(host,HOST);pairs=[line.split() for line in ledger.read_text().splitlines()]
    pins={path:pin for pin,path in pairs}
    require(len(pins)==len(pairs) and set(pins)=={f"{tag}/{k}.json" for tag in PERIODS
            for k in ("scope-start","scope-end","result","stream")})
    summary={};dense={};physical={};seen=set();prev=0;cross={}
    for tag in PERIODS:
        g,role,key=tag.split("-");g=int(g[1:]);path=root/tag
        def receipt(k):return read(path/(k+".json"),pins[f"{tag}/{k}.json"])
        start,end,r,wire=map(receipt,("scope-start","scope-end","result","stream"))
        require(verify_scope(start,end,g,prev,seen)=="finished" and end["peak"]<=g<<30)
        seen.add(end["scope"]);prev=end["end"]
        verify_admission(GPU,r["idle"]);require((r["gpu"],r["manifest"],r["probe"],r["map"])==(GPU,MANIFEST,FIT,MAP))
        prompt=np.load(BytesIO(bound_bytes(swap/"panels"/(key+".npy"),PINS[key],65536)),
                       allow_pickle=False)[0,:16].tolist()
        req=encode_request(prompt,4,"own")
        require(wire["rc"]==0 and wire["request"]==req and start["begin"]<=wire["launch"]<wire["events"][-1][1]<=end["end"])
        events=score_events(wire["launch"],wire["events"],req,"own");require(events==wire["scores"])
        tokens=events["tokens"];ids=prompt+tokens[:-1];n=len(ids)
        pin=r["archive"] if role=="oracle" else r["panels"]["own"]["archive"]
        x,c=archive(path/"own.npz",pin,n)
        require(x[15:].argmax(1).tolist()==tokens)
        groups=c.reshape(n,32,59,8).astype("i4")
        require(np.all(groups[...,0]%8==0) and np.all(np.diff(groups,axis=-1)==1))
        s=summary[tag]=dict(tokens=tokens,positions=n,stop=events["stop"],host_peak=end["peak"],
            host_max_events=end["events"]["max"],ttft_ns=events["ttft_ns"],decode_ns=events["decode_ns"])
        if role=="oracle":
            require(r["inputs"]==ids and r["emitted"]==tokens);dense[key]=(ids,x,c);continue
        previous=prior["periods"][f"g{g}-r0-eight-exact"];expected=previous["panels"][key]
        check_policy(r)
        require(r["host_admission"]==dict(gib=g,scope=end["scope"],total_gpu_cap_verified=False)
                and r["pool"]==previous["pool"] and 0<r["host_peak"]<=end["peak"] and
                r["host_cap"]==g<<30 and r["swap_cap"]==r["memory_events"]["oom"]==r["memory_events"]["oom_kill"]==0
                and 0<r["gpu_allocated_peak"]<=r["peak_reserved"]<=r["gpu_allocator_cap"]==admission_limits(g)[2]
                and (r["kernel"],r["leaf_queue_kernel"],r["package"],r["index"])==(LIB,QUEUE,PKG,INDEX)
                and r["host_kernel"] is None and r["static_gpu"]==0 and set(r["panels"])=={"own"})
        steps=r["panels"]["own"]["steps"];require(len(steps)==n)
        for i,step in enumerate(steps):
            target=expected["warm_file_h2d" if i else "cold_file_h2d"]
            require(step["input"]==ids[i] and step["next"]==int(x[i].argmax())
                    and step["sources"]==(expected["warm_sources"] if i else dict(gpu=0,ram=0,disk=224))
                    and step["embedding"]==[8192,8192] and step["pages"]==check_queue(c[i],step["leaf_queue"])
                    and [v+8192+(59<<20) for v in step["base"]]==target
                    and type(step["guest_read_bytes"]) is int and step["guest_read_bytes"]>=0)
        ref_ids,y,p=dense[key]
        common=next((j for j,(a,b) in enumerate(zip(ids,ref_ids)) if a!=b),min(n,len(ref_ids)))
        proof=compare_outputs(x[:common],c[:common],(y[:common],p[:common]))
        s.update(proof=proof,common_positions=common,warm_file_h2d=expected["warm_file_h2d"],
                 own_equal=tokens==summary["g4-oracle-"+key]["tokens"],torch_reserved=r["peak_reserved"])
        if key not in physical:physical[key]=(x,c)
        else:
            other,choices=physical[key]
            cross[key]=bool(np.array_equal(x.view("u4"),other.view("u4")) and np.array_equal(c,choices))
    passed=all(s["own_equal"] and s["common_positions"]==s["positions"] and s["proof"]["passed"]
               for k,s in summary.items() if "physical" in k) and all(cross.values())
    return dict(periods=summary,physical_exact=cross,passed=passed,external_clock=False,total_gpu_cap=False)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("study","swap","host_report","ledger"):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(audit(a.study,a.swap,a.host_report,a.ledger),sort_keys=True,allow_nan=False))
