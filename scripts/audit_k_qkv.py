"""Audit scored live requests and the distinct weight, shared activation and guest-I/O ledgers."""
import argparse
import json
from pathlib import Path
from statistics import mean
import numpy as np
from audit_k_host import (bounded,MANIFEST,need,GPU,verify_admission,sha256_file,read_score_rows,
                          check_head,check_call,score_delta,common_nll,npfile)
from audit_k_wire import read_increments
from audit_original_k_requests import PRIMARY
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request,score_events
from harpq.k_transfer import gains
from harpq.k_place import attention_layout
from harpq.k_resident import cost
from harpq.k_requests import PANEL
from k_wire_weights import packet_inventory
from launch_k_host import qkv_design,rows_design,SEAL
from launch_k_wire import HEAD_PRIMARY


def group_bill(calls,expected,index):
    bill=[0]*6
    for call,names in zip(calls,expected,strict=True):
        shapes=[index[n]["shape"] for n in names];cols=shapes[0][1]
        need(all(c==cols for _,c in shapes) and len(call)==6 and
             call[:3]==[names,4*cols,4*sum(r for r,_ in shapes)] and
             all(type(ns) is int and ns>0 for ns in call[3:]),"invalid shared attention activation")
        bill=[a+b for a,b in zip(bill,[1,*call[1:]],strict=True)]
    return bill


def step_ledger(actual,base,index,mode,i,host_sha=None):
    check_head(actual,True,i)
    need(all(actual[k]==base[k] for k in ("sources","occupied","kv","count","head")),"changed placement or KV")
    s,b=actual["scope"],base["scope"];t,b0=s["transfer"],b["transfer"]
    need(all(s[k]==b[k] for k in ("kernel","dense","limit","swap")) and
         t["host_sha"]==(host_sha or b0["host_sha"]) and
         all(t[k]==b0[k] for k in ("host_mode","slot_bytes")),"changed serving operator")
    need([v[:3] for v in t["host"]]==[v[:3] for v in b0["host"]],"different FFN hits")
    for c in t["host"]:check_call(c,c[0],index[c[0]]["shape"])
    used=[];expected=[]
    for (n,k,f,u),source in zip(base["traffic"],base["sources"],strict=True):
        if i and mode!="base" and n.split(".")[2] in ("attn_q","attn_k","attn_v"):
            need(source=="ram" and f==0 and u>0,"not an actual RAM weight hit")
            used.append(n);u=0
        expected.append([n,k,f,u])
    need(actual["traffic"]==expected and s["fused"]==[n for n in b["fused"] if n not in used]
         and t["uploads"]==[n for n in b0["uploads"] if n not in used],"changed GPU compute or weight bill")
    need(actual["io"][1]-actual["io"][0]>=sum(v[2] for v in expected),"understated I/O")
    if used:
        need(used==[f"blk.{j}.attn_{r}.weight" for j in range(32) for r in "qkv"],"wrong QKV order")
    groups=[used[j:j+3] for j in range(0,len(used),3)] if mode=="group" else [[n] for n in used]
    need(t.get("qkv_mode","base")==mode,"wrong QKV path")
    return [sum(v[3] for v in expected),*group_bill(t.get("qkv",[]),groups,index)]


def row_admission(step,slots,i,enabled):
    t=step["scope"]["transfer"]
    if not enabled:
        need("admitted_rows" not in t and "row_dots" not in t,"unexpected row path")
        return 0
    bill={n:u for n,k,f,u in step["traffic"] if slots.get(n)=="ram" and ".ffn_" in n}
    packed=t["admitted_rows"];dots=t["row_dots"]
    need(len(bill)==55 and [v[:2] for v in packed]==([] if i else [[n,u] for n,u in bill.items()]) and
         all(len(v)==3 and type(v[2]) is int and v[2]>0 for v in packed) and
         dots==(list(bill) if i else []) and dots==[v[0] for v in t["host"]],"missing or extra row conversion")
    return sum(v[2] for v in packed)


def placed_step(step,old,slots,idx,i):
    if not i:return step_ledger(step,old,idx,"base",i)
    check_head(step,True,i)
    need(all(step[k]==old[k] for k in ("occupied","kv","count","head")),"different capacity or state")
    expected=[];sources=[];cpu=[];gpu=[];uploads=[]
    for n,depth,old_file,_ in old["traffic"]:
        tier=slots[n];is_cpu=tier=="ram" and ".ffn_" in n
        dma=cost(n,idx[n])[1] if tier=="ram" and not is_cpu else 0
        need(old_file==0,"not a warm fixture")
        sources.append(tier);expected.append([n,depth,0,dma]);(cpu if is_cpu else gpu).append(n)
        if dma:uploads.append(n)
    b=old["scope"];s=step["scope"];t=s["transfer"];b0=b["transfer"]
    need(expected==step["traffic"] and sources==step["sources"] and all(s[k]==b[k] for k in ("kernel","dense","swap","limit"))
         and all(t[k]==b0[k] for k in ("slot_bytes","host_mode","host_sha")) and t["uploads"]==uploads and
         s["fused"]==gpu and [v[0] for v in t["host"]]==cpu and len(cpu)==80 and len(uploads)==3 and
         sum(v[3] for v in expected)==7077888 and "qkv" not in t and "row_dots" not in t,"placement dispatch")
    for c,n in zip(t["host"],cpu,strict=True):check_call(c,n,idx[n]["shape"])
    return [sum(v[3] for v in expected),0,0,0,0,0,0]


def audit(root,previous,requests,fixture,manifest,row_sha=None,placement=False):
    head=bounded(previous/"audit.json",HEAD_PRIMARY);oracle=bounded(requests/"audit.json",PRIMARY)
    idx=bounded(manifest,MANIFEST)["index"];meta=bounded(fixture/"wire-weights/seal.json",SEAL)
    ids=npfile(requests/"panel/ids.npy",PANEL);inventory=packet_inventory(manifest)
    cases={};groups=set();lines=[]
    for tag,row,h,arm,g,_ in (rows_design(placement) if row_sha or placement else qkv_design()):
        mode=tag.rsplit("-",1)[1]
        tag0=f"d{tag[1]}-g4-r{row}-{h}-host-q8x2-head";hp=previous/"out"/tag0/"packet"
        hr=bounded(hp/"run.json",head["cases"][tag0]["run"]);hs=read_score_rows(hp/"scores.npy",hr["scores"],32)
        key=f"r{row}-{h}-4-ahead";op=requests/"out"/key
        gr=bounded(op/"run.json",oracle["cases"][key]["raw"]);gs=read_score_rows(op/"scores.npy",gr["scores"],32)
        d=root/"out"/tag;s=d/"stream";p=d/"packet"
        raw=json.loads((s/"raw.json").read_bytes());r=json.loads((p/"run.json").read_bytes())
        for idle in (r["idle"],raw["idle"]):verify_admission(GPU,idle)
        cmd=raw["command"];ev=dict(l.split() for l in raw["memory_events"].splitlines())
        need(raw["rc"]==0 and raw["request"]==encode_request(ids[row].tolist(),8,h) and
             (raw["gpu"],raw["row"],raw["mode"],raw["panel"],raw["limit"],raw["swap"],raw["swap_current"],
              raw["client_vram_cap"])==(GPU,row,h,PANEL,g<<30,0,0,None) and raw["peak"]>0 and
             r["scope"]==raw["cgroup"] and r["scope"] not in groups and ev["oom"]==ev["oom_kill"]=="0" and
             raw["filesystem_cold_verified"] and (raw["cold"]["arm"],raw["cold"]["seal"])==("packet",SEAL)
             and sha256_file(s/"stderr")==raw["stderr"],"wrong wire scope")
        qmode=mode if not row_sha and not placement else "base"
        need("--fused-head" in cmd and cmd[cmd.index("--arm")+1]==arm and "--window" not in cmd and
             ("--native-rows" in cmd)==(mode=="rows") and
             ("--attention-layout" in cmd)==(mode=="layout") and
             "--stall-trace" not in cmd and (cmd[cmd.index("--qkv")+1] if "--qkv" in cmd else "base")==qmode,
             "wrong executable mode")
        check_cold_pages(inventory,meta["packet"],raw["cold"]);groups.add(r["scope"])
        sizes={n:cost(n,idx[n])[1] for n in hr["slots"]}
        layout=attention_layout(sizes,hr["slots"]) if mode=="layout" else hr["slots"]
        need(r["slots"]==layout and all(sum(sizes[n] for n,t in layout.items() if t==tier)==
             sum(sizes[n] for n,t in hr["slots"].items() if t==tier) for tier in ("ram","gpu")),"different plan capacity")
        need(all(r[k]==hr[k] for k in ("prompt","storage","aux","cal","cert","gpu","gib","row","empty",
                                        "history","seal","mode","extra")),"wrong request or placement")
        clock=score_events(raw["launch"],raw["events"],raw["request"],h)
        scores=read_score_rows(p/"scores.npy",r["scores"],32);steps=r["steps"];inputs=[v["input"] for v in steps]
        need(clock==json.loads((s/"scores.json").read_bytes()) and clock["stop"]==r["stop"] and
             clock["tokens"]==scores.argmax(1).tolist()==[t["token"] for t in steps] and inputs==clock["last_inputs"]
             and np.array_equal(scores[0],hs[0]) and (mode not in ("base","rows") or r["scores"]==hr["scores"]),"score or emission")
        need(r["rows"]==[[15+len(steps),16],[32000,128]],"wrong vocabulary traversal")
        ledgers=[placed_step(v,hr["steps"][i],layout,idx,i) if mode=="layout" else
                 step_ledger(v,hr["steps"][i],idx,qmode,i,row_sha) for i,v in enumerate(steps)]
        delta=score_delta(scores,gs,inputs,[v["input"] for v in gr["steps"]])
        direct=score_delta(scores,hs,inputs,[v["input"] for v in hr["steps"]])
        reads=read_increments(raw["client_io"],len(raw["events"]),r["pid"])
        parity=(len(steps)==8 and clock["tokens"]==[v["token"] for v in gr["steps"]]==[v["token"] for v in hr["steps"]]
                and all(v["rows"]==8 and v["outside"]==0 for v in (direct,delta)))
        cases[tag]=dict(run=sha256_file(p/"run.json"),wire=sha256_file(s/"raw.json"),scores=r["scores"],peak=raw["peak"],
                        first_ms=clock["ttft_ns"]/1e6,gaps=[v/1e6 for v in clock["decode_ns"]],reads=reads,
                        warm=ledgers[1:],delta=delta,direct=direct,parity=parity,
                        nll=common_nll(h,scores,ids[row,16:16+len(steps)]))
        if row_sha or placement:
            case=cases[tag]
            case["pack_ns"]=sum(row_admission(v,r["slots"],i,mode=="rows") for i,v in enumerate(steps)) if row_sha else 0
            case["host_ms"]=[[sum(c[j] for c in v["scope"]["transfer"]["host"])/1e6 for j in (3,4,5)] for v in steps[1:]]
        lines.extend(["START "+tag,"DONE "+tag])
    need((root/"runs.log").read_text().splitlines()==lines,"incomplete experiment")
    tags=[k[:-4] for k in cases if k.endswith("-base")]
    summary={}
    candidate="layout" if placement else "rows"
    for old,new in ((("base",candidate),) if row_sha or placement else (("base","separate"),("base","group"),("separate","group"))):
        a,b=([cases[k+v] for k in tags] for v in (old,new))
        allrows=a+b
        clock=gains([r["gaps"] for r in a],[r["gaps"] for r in b]) if all(len(r["gaps"])==7 for r in allrows) else None
        identical=all(x["scores"]==y["scores"] for x,y in zip(a,b,strict=True))
        passed=all(r["parity"] and r["peak"]<=4<<30 for r in allrows) and bool(clock and clock["passed"])
        summary[old+"-"+new]=dict(clock=clock,passed=passed and (old=="base" or identical),identical=identical)
    summary["arms"]={}
    for mode in (("base",candidate) if row_sha or placement else ("base","separate","group")):
        arm=[cases[k+mode] for k in tags];rr=[a for c in arm for a in c["warm"]]
        if rr:need(all(v[:4]==rr[0][:4] for v in rr),"inconsistent warm traffic")
        summary["arms"][mode]=dict(weight_calls_d2h_h2d=rr[0][:4] if rr else None,
            qkv_ms=[mean(v[i] for v in rr)/1e6 for i in (4,5,6)] if rr else None,
            peak=max(r["peak"] for r in arm),first_ms=mean(r["first_ms"] for r in arm),parity=all(r["parity"] for r in arm),
            largest=max(r["delta"]["max_abs"] for r in arm),outside=sum(r["delta"]["outside"] for r in arm),
            read_bytes=sum(sum(r["reads"]) for r in arm))
        if row_sha or placement:
            summary["arms"][mode].update(pack_ms=mean(v["pack_ns"] for v in arm)/1e6,
                host_ms=[mean(a[i] for v in arm for a in v["host_ms"]) for i in range(3)])
    result=dict(cases=cases,summary=summary,head=HEAD_PRIMARY,oracle=PRIMARY,fixture=SEAL,publication_gate=False)
    if row_sha:result["row_sha"]=row_sha
    if placement:result["host_sha"]=head["host_sha"]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","previous","requests","fixture","manifest"):p.add_argument(n,type=Path)
    group=p.add_mutually_exclusive_group();group.add_argument("--row-sha");group.add_argument("--placement",action="store_true")
    a=p.parse_args();print(json.dumps(audit(**vars(a)),sort_keys=True,allow_nan=False))
