"""Replay the three matched real-model wire clients without needing CUDA or weights."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from audit_k_cold import verify_auth
from audit_k_gate import contrast
from audit_k_host import (GPU, MANIFEST, bounded, check_call, need, npfile, read_score_rows,
                          score_delta, sha256_file, verify_admission)
from audit_k_wire import match_head, read_increments
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request, score_events
from harpq.k_anchor import WIDTH
from harpq.k_requests import PANEL
from harpq.k_stripe import PARENT, design
from k_wire_weights import packet_inventory
from launch_k_host import SEAL, validate_oom
from launch_k_wire import auth_budgets


def check_stripe(v, name, meta, mode):
    rows, cols = meta["shape"]
    size = rows//4 * (cols//256) * sum(WIDTH[meta["kind"]])
    need(len(v)==8 and rows%512==0 and v[:4]==[name, rows//4, rows*3//4, size]
         and all(type(b) is bool for b in v[4:6]) and all(type(n) is int and n>0 for n in v[6:])
         and (mode=="overlap" or (mode=="serial" and v[4:6]==[False,True])), "wrong striped work/event")


def check_steps(r, ref, raw, index, mode):
    steps, bills = [], []
    split = mode!="cpu"
    for i, (s, b) in enumerate(zip(r["steps"], ref["steps"])):
        t, old = s["scope"]["transfer"], b["scope"]["transfer"]
        names = [v[0] for v in old["host"]]
        need(len(names)==len(set(names))==(80 if i else 0) and len(t["host"])==len(names), "host demand changed")
        need(("stripes" in t)==split and t.get("stripe_mode","cpu")==mode and
             len(t.get("stripes",[]))==(len(names) if split else 0), "stripe coverage")
        sizes = {}
        for j,(n,call) in enumerate(zip(names,t["host"],strict=True)):
            m = index[n]; rows,cols=m["shape"]
            need(r["slots"][n]=="ram" and ".ffn_" in n, "stripe not from RAM FFN")
            check_call(call,n,(rows*3//4 if split else rows,cols))
            if split:
                stripe=t["stripes"][j];check_stripe(stripe,n,m,mode)
                sizes[n]=stripe[3]
        traffic=[]
        for n,depth,file,h2d in b["traffic"]:
            if n in sizes:
                need(depth==len(WIDTH[index[n]["kind"]]) and file==h2d==0,"not an entirely resident chain")
            traffic.append([n,depth,file,h2d+sizes.get(n,0)])
        uploads=([v[0] for v in traffic if v[0] in sizes or v[0] in old["uploads"]]
                 if sizes else old["uploads"])
        steps.append(b | dict(traffic=traffic,input=s["input"],token=s["token"],
                              scope=b["scope"] | dict(transfer=old | dict(uploads=uploads))))
        verify_auth(s["scope"]["auth"],"parallel",index,r["slots"],r["steps"][0]["traffic"],s["traffic"],i)
        need(s["scope"].get("expanded",[])==b["scope"].get("expanded",[]) and
             not {"cold_jobs","cold_profile"}.intersection(s["scope"]), "prefill mechanism changed")
        if i:
            stripes=t.get("stripes",[])
            bills.append(dict(extra_h2d=sum(sizes.values()),total_h2d=sum(w[3] for w in traffic),
                              cpu_ns=sum(c[4] for c in t["host"]),enqueue_ns=sum(c[6] for c in stripes),
                              wait_query_ns=sum(c[7] for c in stripes),pending=sum(c[4] for c in stripes),
                              complete_after=sum(c[4] and c[5] for c in stripes),calls=len(stripes)))
    oracle=ref | dict(scores=r["scores"],stop=r["stop"],steps=steps)
    # Actual activation shapes and charges have been checked above, not replaced with full CPU calls.
    match_head(r,oracle,raw,host_check=lambda *_: None)
    return bills


def audit(root, previous, fixture, manifest):
    parent=bounded(previous/"audit.json",PARENT)
    need(4 in auth_budgets(parent,parent["expand_kernel"]), "unqualified parent")
    index=bounded(manifest,MANIFEST)["index"];inventory=packet_inventory(manifest)
    seal=bounded(fixture/"wire-weights/seal.json",SEAL);ids=npfile(fixture/"panel/ids.npy",PANEL)
    scopes=set();cases={};lines=[]
    for tag,row,h,_,g,_ in design():
        mode=tag.rsplit("-",1)[1]; pt=f"c{tag[1]}-g4-r{row}-{h}-parallel"
        prev=previous/"out"/pt; seals=parent["cases"][pt]
        ref=bounded(prev/"packet/run.json",seals["run"])
        d=root/"out"/tag;s=d/"stream";p=d/"packet";lines.append("START "+tag)
        if (d/"failure.json").exists():
            fail=json.loads((d/"failure.json").read_bytes());validate_oom(fail,tag,g)
            need(fail["unit"] not in scopes and not (s/"raw.json").exists(),"conflicting failure")
            scopes.add(fail["unit"]);lines.append("OOM "+tag)
            cases[tag]=dict(failure="oom-kill",proof=sha256_file(d/"failure.json"));continue
        raw=json.loads((s/"raw.json").read_bytes());r=json.loads((p/"run.json").read_bytes())
        cmd=bounded(prev/"stream/raw.json",seals["wire"])["command"]
        old_dir, new_dir = Path(cmd[8]), Path(raw["command"][8])
        need(old_dir.parts[-3:]==("out",pt,"packet") and new_dir.parts[-3:]==("out",tag,"packet")
             and new_dir.parents[3]==old_dir.parents[3] and new_dir.parents[2]!=old_dir.parents[2],"wrong output scope")
        cmd[8]=str(new_dir)
        need(raw["command"]==cmd+([] if mode=="cpu" else ["--stripe",mode]),"unexpected client argument")
        for idle in (raw["idle"],r["idle"]):verify_admission(GPU,idle)
        need((raw["gpu"],raw["row"],raw["mode"],raw["panel"],raw["rc"],raw["limit"],raw["swap"],raw["swap_current"],
              raw["client_vram_cap"],raw["cold"]["seal"],raw["cold"]["arm"])==(GPU,row,h,PANEL,0,4<<30,0,0,None,SEAL,"packet")
             and raw["peak"]>0 and raw["filesystem_cold_verified"] and sha256_file(s/"stderr")==raw["stderr"]
             and raw["cgroup"] not in scopes and raw["cgroup"].startswith("run-"),"wrong process envelope")
        scopes.add(raw["cgroup"]);ev=dict(v.split() for v in raw["memory_events"].splitlines())
        need(ev["oom"]==ev["oom_kill"]=="0","hidden OOM");check_cold_pages(inventory,seal["packet"],raw["cold"])
        need(raw["request"]==encode_request(ids[row].tolist(),8,h),"wrong request")
        clock=score_events(raw["launch"],raw["events"],raw["request"],h)
        mat=read_score_rows(p/"scores.npy",r["scores"],32)
        orig=read_score_rows(prev/"packet/scores.npy",ref["scores"],32)
        need(clock==json.loads((s/"scores.json").read_bytes()) and clock["tokens"]==mat.argmax(1).tolist()==
             [v["token"] for v in r["steps"]] and clock["last_inputs"]==[v["input"] for v in r["steps"]]
             and clock["stop"]==r["stop"] and 0<len(mat)<=len(orig)==8 and np.array_equal(mat[0],orig[0]),"invalid wire or prefill")
        delta=score_delta(mat,orig,clock["last_inputs"],[v["input"] for v in ref["steps"]])
        parity=(delta["rows"]==8 and delta["outside"]==0 and np.array_equal(mat.argmax(1),orig.argmax(1)))
        need(mode!="cpu" or r["scores"]==ref["scores"],"changed CPU control")
        bills=check_steps(r,ref,raw,index,mode)
        reads=read_increments(raw["client_io"],len(mat)+1,r["pid"])
        cases[tag]=dict(run=sha256_file(p/"run.json"),wire=sha256_file(s/"raw.json"),scores=r["scores"],
                        delta=delta,parity=bool(parity),peak=raw["peak"],first=clock["ttft_ns"]/1e6,
                        gaps=[n/1e6 for n in clock["decode_ns"]],bills=bills,reads=reads,
                        gpu_peaks=[max(v["memory"][i] for v in r["steps"]) for i in (1,3)])
        lines.append("DONE "+tag)
    need(lines==(root/"runs.log").read_text().splitlines(),"incomplete or reordered requests")
    def group(m):return [cases[f"z{rep}-g4-r{row}-{h}-{m}"] for rep in (0,1) for row,h in ((1,"own"),(3,"common"))]
    summary={}
    for m in ("cpu","serial","overlap"):
        seq=group(m)
        if any("failure" in v or len(v["gaps"])!=7 for v in seq):continue
        bills=[b for v in seq for b in v["bills"]]
        summary[m]=dict(first=mean(v["first"] for v in seq),
                        mean_bill={k:mean(b[k] for b in bills) for k in bills[0]},
                        gpu_peaks=[max(v["gpu_peaks"][j] for v in seq) for j in (0,1)],
                        host_peak=max(v["peak"] for v in seq),max_error=max(v["delta"]["max_abs"] for v in seq),
                        warm_reads=sum(sum(v["reads"]) for v in seq))
    same_stripes=all("scores" in a and a["scores"]==b.get("scores") for a,b in zip(group("serial"),group("overlap")))
    for a,b in (("cpu","overlap"),("cpu","serial"),("serial","overlap")):
        left,right=group(a),group(b)
        if a not in summary or b not in summary:result=dict(passed=False,reason="OOM or short horizon")
        else:
            result=contrast(left,right)
            result["passed"] &= same_stripes and all(v["parity"] and not any(v["reads"]) for v in left+right)
        summary[a+":"+b]=result
    return dict(parent=PARENT,cases=cases,summary=summary,split_scores_identical=same_stripes,formal_gate=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","previous","fixture","manifest"):parser.add_argument(name,type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),sort_keys=True,allow_nan=False))
