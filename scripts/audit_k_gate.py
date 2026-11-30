"""Same real requests, verified weight traffic, exact scores, and actual FFN activation crossings."""
import argparse,json
from pathlib import Path
from statistics import mean
from audit_k_host import bounded,check_call,MANIFEST,need,GPU,verify_admission,sha256_file,npfile
from audit_k_wire import match_head,read_increments
from audit_k_qkv import group_bill
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request,score_events
from harpq.k_requests import PANEL
from harpq.k_transfer import gains
from k_wire_weights import packet_inventory
from launch_k_host import gate_design,SEAL,validate_oom

PARENT="7ef618df41740016b70a3d25b5ed0a72d4c03eeed17aab1a49987819ee32ed6e"


def host_ledger(transfer,old,index,mode):
    singles=[];pairs=[];i=0
    while i<len(old):
        n=old[i][0]
        if mode!="base" and n.endswith(".ffn_gate.weight") and i+1<len(old) and old[i+1][0]==n.replace("_gate.","_up."):
            pairs.append([n,old[i+1][0]]);i+=2
        else:singles.append(n);i+=1
    need(transfer.get("gate_mode","base")==mode,"wrong FFN grouping")
    bill=group_bill(transfer.get("gate_calls",[]),pairs,index)
    for n,call in zip(singles,transfer["host"],strict=True):
        check_call(call,n,index[n]["shape"]);bill=[a+b for a,b in zip(bill,[1,*call[1:]],strict=True)]
    return bill


def contrast(a,b):
    need(len(a)==len(b)==4,"not four matched requests")
    if any("failure" in v for v in a+b):return dict(passed=False,reason="OOM, no time imputation")
    clock=gains([v["gaps"] for v in a],[v["gaps"] for v in b])
    ttft=mean(v["first"] for v in b)/mean(v["first"] for v in a)
    p95=clock["new"]["p95"]/clock["old"]["p95"]
    return dict(clock=clock,ttft_ratio=ttft,p95_ratio=p95,passed=clock["passed"] and ttft<=1.05 and p95<=1.05
                and all(v["peak"]<=4<<30 for v in a+b))


def audit(root,previous,fixture,manifest,pair_sha=None,staging=False):
    need(bool(pair_sha)!=staging,"select exactly one study")
    if staging:
        from audit_k_stage_budget import expected,stage_events,memory_gate
    prev=bounded(previous/"audit.json",PARENT);expand=prev["expand_kernel"]
    index=bounded(manifest,MANIFEST)["index"];inventory=packet_inventory(manifest)
    seal=bounded(fixture/"wire-weights/seal.json",SEAL);ids=npfile(fixture/"panel/ids.npy",PANEL)
    cases={};lines=[];scopes=set()
    for tag,row,h,arm,g,_ in gate_design(staging):
        mode=tag.rsplit("-",1)[1];name=f"c{tag[1]}-g4-r{row}-{h}-expand"
        ref=bounded(previous/"out"/name/"packet/run.json",prev["cases"][name]["run"])
        d=root/"out"/tag;s=d/"stream";p=d/"packet";lines.append("START "+tag)
        if (d/"failure.json").exists():
            rec=json.loads((d/"failure.json").read_bytes());validate_oom(rec,tag,g)
            need(not (s/"raw.json").exists() and rec["unit"] not in scopes,"conflicting failed scope")
            scopes.add(rec["unit"]);cases[tag]=dict(failure="oom-kill",proof=sha256_file(d/"failure.json"))
            lines.append("OOM "+tag);continue
        raw=json.loads((s/"raw.json").read_bytes());r=json.loads((p/"run.json").read_bytes());cmd=raw["command"]
        switch="--stage-budget" if staging else "--ffn"
        need(("--ffn" if staging else "--stage-budget") not in cmd and (cmd[cmd.index(switch)+1] if switch in cmd else "base")==mode and
             ("--pair-lib" in cmd)==("--pair-sha" in cmd)==(mode=="pair") and
             (mode!="pair" or cmd[cmd.index("--pair-sha")+1]==pair_sha) and "--expand-lib" in cmd and
             cmd[cmd.index("--expand-sha")+1]==expand and "--attention-layout" in cmd and
             not {"--cold","--window","--qkv","--native-rows","--stall-trace"}.intersection(cmd),"wrong client")
        for idle in (raw["idle"],r["idle"]):verify_admission(GPU,idle)
        need((raw["gpu"],raw["mode"],raw["row"],raw["panel"],raw["rc"],raw["limit"],raw["swap"],raw["swap_current"],
              raw["client_vram_cap"],raw["cold"]["arm"],raw["cold"]["seal"])==(GPU,h,row,PANEL,0,4<<30,0,0,None,"packet",SEAL)
             and raw["peak"]>0 and raw["filesystem_cold_verified"] and sha256_file(s/"stderr")==raw["stderr"] and
             raw["cgroup"] not in scopes and raw["cgroup"].startswith("run-"),"wrong resource envelope")
        scopes.add(raw["cgroup"]);ev=dict(l.split() for l in raw["memory_events"].splitlines())
        need(ev["oom"]==ev["oom_kill"]=="0","OOM");check_cold_pages(inventory,seal["packet"],raw["cold"])
        need(raw["request"]==encode_request(ids[row].tolist(),8,h) and sha256_file(p/"scores.npy")==r["scores"],"input or scores")
        bill=[]
        def check(t,b,i):
            v=host_ledger(t,b["host"],index,"base" if staging else mode)
            need(len(b["host"])==(80 if i else 0) and len(t.get("gate_calls",[]))==(27 if i and mode!="base" and not staging else 0),
                 "not the expected FFN coverage")
            bill.append(v)
        if staging:
            stage_events(r,ref,mode)
            match_head(r,expected(ref,index,mode),raw,host_check=check)
        else:match_head(r,ref,raw,host_check=check)
        for i,(a,b) in enumerate(zip(r["steps"],ref["steps"],strict=True)):
            need(a["scope"].get("expanded",[])==b["scope"].get("expanded",[]) and
                 len(a["scope"].get("expanded",[]))==(0 if i else 224),"changed native prefill")
        clock=score_events(raw["launch"],raw["events"],raw["request"],h)
        need(clock==json.loads((s/"scores.json").read_bytes()) and clock["tokens"]==[v["token"] for v in r["steps"]]
             and clock["stop"]==r["stop"]=="horizon" and len(clock["decode_ns"])==7,"invalid wire clock")
        reads=read_increments(raw["client_io"],9,r["pid"]);need(not any(reads),"warm guest read")
        cases[tag]=dict(run=sha256_file(p/"run.json"),wire=sha256_file(s/"raw.json"),scores=r["scores"],
                        first=clock["ttft_ns"]/1e6,gaps=[v/1e6 for v in clock["decode_ns"]],peak=raw["peak"],
                        reads=reads,host=bill[1:]);lines.append("DONE "+tag)
        if staging:
            cases[tag].update(mem=[s["memory"] for s in r["steps"]],weight_h2d=[sum(v[3] for v in s["traffic"]) for s in r["steps"][1:]])
    need(lines==(root/"runs.log").read_text().splitlines(),"missing or reordered requests")
    def rows(m):return [cases[f"{'t' if staging else 'g'}{rep}-g4-r{row}-{h}-{m}"] for rep in (0,1) for row,h in ((1,"own"),(3,"common"))]
    modes=("base","size","keep") if staging else ("base","share","pair")
    decide=memory_gate if staging else contrast
    summary={a+":"+b:decide(rows(a),rows(b)) for a,b in ((modes[0],modes[2]),(modes[0],modes[1]),(modes[1],modes[2]))}
    for m in modes:
        v=rows(m)
        if any("failure" in c for c in v):continue
        host=[k for c in v for k in c["host"]];need(all(x[:3]==host[0][:3] for x in host),"varying byte accounting")
        summary[m]=dict(first=mean(c["first"] for c in v),calls_d2h_h2d=host[0][:3],
                        host_ms=[mean(x[i] for x in host)/1e6 for i in (3,4,5)])
    return dict(parent=PARENT,fixture=SEAL,pair_sha=pair_sha,expand=expand,cases=cases,summary=summary,formal_gate=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","previous","fixture","manifest"):p.add_argument(n,type=Path)
    p.add_argument("pair_sha",nargs="?");p.add_argument("--staging",action="store_true")
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
