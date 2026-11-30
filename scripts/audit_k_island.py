"""Audit real FFN intermediate residency, authenticated model work, numerical and time gates."""
import argparse,json
from pathlib import Path
from statistics import mean
import numpy as np
from audit_k_gate import contrast
from audit_k_host import bounded,read_score_rows,score_delta,check_call,MANIFEST,need,GPU,verify_admission,sha256_file,npfile
from audit_k_wire import match_head,read_increments
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request,score_events
from harpq.k_requests import PANEL
from k_wire_weights import packet_inventory
from launch_k_host import gate_design,SEAL,validate_oom
from launch_k_wire import KEEP_RECEIPT


def movement(t,old,index,enabled):
    names=[c[0] for c in old];groups=[];singles=[]
    i=0
    while i<len(names):
        n=names[i];keys=[n,n.replace("_gate.","_up."),n.replace("_gate.","_down.")]
        if enabled and n.endswith(".ffn_gate.weight") and names[i:i+3]==keys:
            groups.append(keys);i+=3
        else:singles.append(n);i+=1
    calls=t.get("islands",[]);need(len(groups)==len(calls) and len(singles)==len(t["host"]),"incomplete FFN coverage")
    for c,g in zip(calls,groups,strict=True):
        r,k=index[g[0]]["shape"]
        need(index[g[1]]["shape"]==index[g[0]]["shape"] and list(index[g[2]]["shape"])==[k,r] and
             c[:3]==[g,4*k,4*k] and len(c)==6 and all(type(n) is int and n>0 for n in c[3:]),"invalid host block receipt")
    for n,c in zip(singles,t["host"],strict=True):check_call(c,n,index[n]["shape"])
    all_calls=calls+t["host"]
    return [len(all_calls)]+[sum(v[j] for v in all_calls) for j in range(1,6)]


def audit(root,previous,fixture,manifest):
    prev=bounded(previous/"audit.json",KEEP_RECEIPT);expand=prev["expand"]
    index=bounded(manifest,MANIFEST)["index"];inventory=packet_inventory(manifest)
    seal=bounded(fixture/"wire-weights/seal.json",SEAL);ids=npfile(fixture/"panel/ids.npy",PANEL)
    cases={};lines=[];scopes=set()
    for tag,row,h,arm,g,_ in gate_design(island=True):
        mode=tag.rsplit("-",1)[1];enabled=mode!="base";name=f"t{tag[1]}-g4-r{row}-{h}-keep"
        parent=previous/"out"/name/"packet";ref=bounded(parent/"run.json",prev["cases"][name]["run"])
        d=root/"out"/tag;p=d/"packet";s=d/"stream";lines.append("START "+tag)
        if (d/"failure.json").exists():
            f=json.loads((d/"failure.json").read_bytes());validate_oom(f,tag,g)
            need(f["unit"] not in scopes and not (s/"raw.json").exists(),"conflicting OOM")
            scopes.add(f["unit"]);cases[tag]=dict(failure="oom-kill",proof=sha256_file(d/"failure.json"));lines.append("OOM "+tag);continue
        r=json.loads((p/"run.json").read_bytes());raw=json.loads((s/"raw.json").read_bytes());cmd=raw["command"]
        need((cmd[cmd.index("--island")+1] if "--island" in cmd else "base")==mode and
             ("--island-rows-lib" in cmd)==(mode=="rows") and cmd[cmd.index("--stage-budget")+1]=="keep" and
             "--attention-layout" in cmd and "--expand-lib" in cmd and cmd[cmd.index("--expand-sha")+1]==expand
             and not {"--ffn","--cold","--qkv","--window","--native-rows","--stall-trace"}.intersection(cmd),"wrong arm")
        for idle in (r["idle"],raw["idle"]):verify_admission(GPU,idle)
        need((raw["gpu"],raw["mode"],raw["row"],raw["panel"],raw["rc"],raw["limit"],raw["swap"],raw["swap_current"],
              raw["client_vram_cap"],raw["cold"]["arm"],raw["cold"]["seal"])==(GPU,h,row,PANEL,0,4<<30,0,0,None,"packet",SEAL)
             and raw["filesystem_cold_verified"] and raw["peak"]>0 and sha256_file(s/"stderr")==raw["stderr"] and
             raw["cgroup"] not in scopes and raw["cgroup"].startswith("run-"),"wrong envelope")
        scopes.add(raw["cgroup"]);ev=dict(l.split() for l in raw["memory_events"].splitlines())
        need(ev["oom"]==ev["oom_kill"]=="0","unexpected OOM");check_cold_pages(inventory,seal["packet"],raw["cold"])
        need(raw["request"]==encode_request(ids[row].tolist(),8,h),"input")
        clock=score_events(raw["launch"],raw["events"],raw["request"],h)
        sc=read_score_rows(p/"scores.npy",r["scores"],32);orig=read_score_rows(parent/"scores.npy",ref["scores"],32)
        need(clock==json.loads((s/"scores.json").read_bytes()) and clock["tokens"]==sc.argmax(1).tolist()==[v["token"] for v in r["steps"]]
             and clock["last_inputs"]==[v["input"] for v in r["steps"]]
             and r["stop"]==clock["stop"] and len(clock["tokens"])<=8 and np.array_equal(sc[0],orig[0]),"invalid scores/prefill/clock")
        delta=score_delta(sc,orig,[v["input"] for v in r["steps"]],[v["input"] for v in ref["steps"]])
        parity=delta["rows"]==8 and delta["outside"]==0 and np.array_equal(sc.argmax(1),orig.argmax(1))
        need(enabled or r["scores"]==ref["scores"],"control changed")
        # Scores and greedy histories are independently measured above, not assumed equal.
        oracle=ref|dict(scores=r["scores"],stop=r["stop"],steps=[
            b|dict(input=a["input"],token=a["token"]) for a,b in zip(r["steps"],ref["steps"])])
        bill=[];gmem=[]
        def check(t,b,i):
            need(("islands" in t)==enabled and ("island_rows" in t)==(mode=="rows"),"unexpected inner FFN path")
            need(all(t[k]==b[k] for k in ("moved","fallback","old_capacity","reachable_capacity")),"changed demand retention")
            need(len(b["host"])==(80 if i else 0) and len(t.get("islands",[]))==(26 if i and enabled else 0),"wrong number of FFNs")
            bill.append(movement(t,b["host"],index,enabled))
            if mode=="rows":
                admitted=[[n,dma] for n,_,_,dma in ref["steps"][0]["traffic"] if ref["slots"][n]=="ram" and ".ffn_" in n]
                need(len(admitted)==80 and t["island_rows"]==([] if i else admitted),"unmatched row conversion or payload")
        match_head(r,oracle,raw,host_check=check)
        for a,b in zip(r["steps"],oracle["steps"],strict=True):
            need(a["scope"].get("expanded",[])==b["scope"].get("expanded",[]),"changed native prefill")
            gmem.append(a["memory"])
        reads=read_increments(raw["client_io"],len(sc)+1,r["pid"]);need(not any(reads),"warm guest I/O")
        cases[tag]=dict(run=sha256_file(p/"run.json"),wire=sha256_file(s/"raw.json"),scores=r["scores"],delta=delta,parity=bool(parity),
                        first=clock["ttft_ns"]/1e6,gaps=[v/1e6 for v in clock["decode_ns"]],peak=raw["peak"],bill=bill[1:],mem=gmem)
        lines.append("DONE "+tag)
    need(lines==(root/"runs.log").read_text().splitlines(),"incomplete or reordered trial")
    def group(m):return [cases[f"i{rep}-g4-r{row}-{h}-{m}"] for rep in (0,1) for row,h in ((1,"own"),(3,"common"))]
    summary={}
    for a,b in (("base","rows"),("base","split"),("split","rows")):
        old,new=group(a),group(b)
        if any("failure" in v or len(v["gaps"])!=7 for v in old+new):res=dict(passed=False,reason="OOM or incomplete horizon")
        else:
            res=contrast(old,new);res["parity"]=all(v["parity"] for v in old+new);res["passed"] &= res["parity"]
        summary[a+":"+b]=res
    for mode in ("base","split","rows"):
        seq=group(mode)
        if any("failure" in v for v in seq):continue
        bills=[w for v in seq for w in v["bill"]]
        need(all(w[:3]==bills[0][:3] for w in bills),"variable activation bytes")
        summary[mode]=dict(calls_bytes=bills[0][:3],times=[mean(w[i] for w in bills)/1e6 for i in (3,4,5)],
            first=mean(v["first"] for v in seq),max_abs=max(v["delta"]["max_abs"] for v in seq),
            max_cgroup=max(v["peak"] for v in seq))
    return dict(parent=KEEP_RECEIPT,expand=expand,cases=cases,summary=summary,formal_gate=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","previous","fixture","manifest"):p.add_argument(n,type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
