"""Replay 4 GiB cold prompt traces without a model, PyTorch, or CUDA."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from audit_k_host import GPU, MANIFEST, bounded, need, npfile, sha256_file, verify_admission
from audit_k_slab import check_attest_pages
from audit_k_wire import match_head, read_increments
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request, score_events
from harpq.k_anchor import WIDTH, layout
from harpq.k_copy_trace import account as host_times
from harpq.k_prompt_clock import account, decision
from harpq.k_requests import PANEL
from harpq.k_spin import warm_cpu
from k_wire_weights import packet_inventory
from launch_k_prompt import PROMPT, WIRE_PARENT, command, design, qualify_body
from launch_k_wire import ATTEST_PRIMARY, SEAL


def stages(index,traffic):
    inv=[]
    for name,depth,file,upload in traffic:
        m=index[name]; planes=[]
        for i,width in enumerate(WIDTH[m["kind"]][:depth]):
            body,aligned=layout(name,m["kind"],*m["shape"],i)
            planes.append((aligned,body,width))
        need((len(planes),sum(s[0] for s in planes),sum(s[1] for s in planes))==(depth,file,upload),
             "wrong stage geometry")
        inv.append((name,planes))
    return inv


def audit(root,previous,fixture,manifest,body=None):
    internal=bounded(previous/"audit.json",ATTEST_PRIMARY)
    prior=bounded(previous/"wire-audit.json",WIRE_PARENT)
    need(prior["primary"]==ATTEST_PRIMARY,"different external baseline")
    index=bounded(manifest,MANIFEST)["index"];inventory=packet_inventory(manifest)
    seal=bounded(fixture/"wire-weights/seal.json",SEAL);ids=npfile(fixture/"panel/ids.npy",PANEL)
    cases={};groups=set();lines=[]
    if body:qualify_body(body)
    for tag,old,row,h,mode in design(bool(body)):
        d=root/"out"/tag;p=d/"packet";stream=d/"stream";traced=mode=="trace"
        frozen=bounded(previous/"wire"/old/"stream/raw.json",prior["records"][old]["raw"])
        key=f"a{old[1]}-g4-r{row}-{h}-attested"
        ref=bounded(previous/"out"/key/"packet/run.json",internal["cases"][key]["run"])
        raw=json.loads((stream/"raw.json").read_bytes());req=json.loads((p/"run.json").read_bytes())
        out=Path(raw["command"][8])
        need(out.parts[-3:]==("out",tag,"packet") and raw["command"]==command(frozen["command"],out,mode),
             "changed client configuration")
        for v in (raw["idle"],req["idle"]):verify_admission(GPU,v)
        check_cold_pages(inventory,seal["packet"],raw["cold"]);check_attest_pages(raw["cold_attestation"])
        events=dict(s.split() for s in raw["memory_events"].splitlines())
        need((raw["gpu"],raw["row"],raw["mode"],raw["panel"],raw["rc"],raw["limit"],raw["swap"],
              raw["swap_current"],raw["client_vram_cap"],raw["cold"]["seal"],raw["cold"]["arm"])==
             (GPU,row,h,PANEL,0,4<<30,0,0,None,SEAL,"packet") and 0<raw["peak"]<=4<<30
             and raw["filesystem_cold_verified"] is True and raw["cgroup"] not in groups
             and raw["cgroup"].endswith(".scope") and events["oom"]==events["oom_kill"]=="0"
             and sha256_file(stream/"stderr")==raw["stderr"],"invalid request envelope")
        groups.add(raw["cgroup"]);match_head(req,ref,raw)
        need(raw["request"]==encode_request(ids[row].tolist(),8,h),"wrong input")
        clock=score_events(raw["launch"],raw["events"],raw["request"],h)
        scores=npfile(p/"scores.npy",ref["scores"])
        need(clock==json.loads((stream/"scores.json").read_bytes()) and clock["stop"]==req["stop"]=="horizon"
             and scores.dtype==np.float32 and scores.shape==(8,32000) and np.isfinite(scores).all()
             and scores.argmax(axis=1).tolist()==clock["tokens"]==[v["token"] for v in req["steps"]]
             and clock["last_inputs"]==[v["input"] for v in req["steps"]],"different scores or clocks")
        warm_cpu(raw["spin"],"default",req["pid"])
        need(all(req["initial"][k]==ref["initial"][k] for k in ("attestation","auth"))
             and not {"body_upload","prompt_events","cold_copy"}.intersection(req["initial"]),"premature reads")
        for i,(v,b) in enumerate(zip(req["steps"],ref["steps"],strict=True)):
            s=v["scope"]
            need(v["memory"]==b["memory"] and all(s.get(k)==b["scope"].get(k) for k in
                 ("expanded","attestation","auth")) and ("prompt_events" in s)==(traced and i==0)
                 and ("cold_copy" in s)==(traced and i==0) and ("body_upload" in s)==(mode=="body" and i==0),
                 "changed admission, memory or profile scope")
        first=req["steps"][0];s=first["scope"]
        entry=cases[tag]=dict(run=sha256_file(p/"run.json"),wire=sha256_file(stream/"raw.json"),
            ttft=clock["ttft_ns"]/1e6,forward=first["ns"]/1e6,
            gaps=[v/1e6 for v in clock["decode_ns"]],peak=raw["peak"],
            reads=read_increments(raw["client_io"],9,req["pid"]))
        if traced:
            inv=stages(index,first["traffic"])
            need(len(inv)==len(set(n for n,_ in inv))==224 and sum(len(v) for _,v in inv)==480,"partial prompt")
            entry["gpu"]=account(s["prompt_events"],[(n,len(v)) for n,v in inv],first["ns"])
            entry["host"]=host_times(s["cold_copy"],inv,first["ns"])
        if mode=="body":
            from k_body_upload import RUNTIME
            inv=stages(index,first["traffic"])
            total=sum(size for _,planes in inv for _,size,_ in planes)
            need(len(inv)==224 and sum(len(v) for _,v in inv)==480 and
                 s["body_upload"]==dict(planes=480,bytes=total,runtime=RUNTIME),"wrong immutable upload bill")
            entry["upload"]=s["body_upload"]
        lines.extend(("START "+tag,"DONE "+tag))
    need((root/"runs.log").read_text().splitlines()==lines,"missing or reordered client")
    a,b=([cases[tag] for tag,_,_,_,m in design(bool(body)) if m==mode] for mode in ("plain","body" if body else "trace"))
    if body:
        from audit_k_cold import paired
        gate=paired(*[[dict(first=v["ttft"],gaps=v["gaps"],peak=v["peak"]) for v in vs] for vs in (a,b)],4<<30)
        return dict(parent=ATTEST_PRIMARY,external=WIRE_PARENT,profile=PROMPT,seal=SEAL,cases=cases,decision=gate,
                    ttft_ms=[mean(v["ttft"] for v in vs) for vs in (a,b)],
                    warm_ms=[mean(t for v in vs for t in v["gaps"]) for vs in (a,b)],
                    p95_ms=[float(np.quantile([t for v in vs for t in v["gaps"]],.95)) for vs in (a,b)],
                    formal_gate=False)
    ext=prior["summary"]["4"];gap=ext["packet"]["first_ms"]-1.05*ext["q4"]["first_ms"]
    gate=decision([v["ttft"] for v in a],[v["ttft"] for v in b],
                  [(v["gpu"]["expand_ns"]+v["gpu"]["linear_ns"])/1e6 for v in b],gap)
    return dict(parent=ATTEST_PRIMARY,external=WIRE_PARENT,seal=SEAL,cases=cases,decision=gate,gap_ms=gap,
                ttft_ms=[mean(v["ttft"] for v in arm) for arm in (a,b)],
                gpu_ms={k:mean(v["gpu"][k] for v in b)/1e6 for k in ("expand_ns","linear_ns")},
                host_ms={k:mean(v["host"][k] for v in b)/1e6 for k in ("read","auth","host","device","other")},
                formal_gate=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","previous","fixture","manifest"):p.add_argument(n,type=Path)
    p.add_argument("--body",type=Path,metavar="SEALED_PROFILE_STUDY")
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
