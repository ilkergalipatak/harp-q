"""Check each first-token clock and its authenticated projection inventory against the selected warm run."""
import argparse
import json
from pathlib import Path
from statistics import mean
import numpy as np
from audit_k_host import bounded,MANIFEST,need,GPU,verify_admission,sha256_file,npfile
from audit_k_wire import match_head,read_increments
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import score_events,encode_request
from harpq.k_anchor import WIDTH,layout
from harpq.k_requests import PANEL
from harpq.k_stall import cold_service
from harpq.k_witness import CHUNK
from k_wire_weights import packet_inventory
from launch_k_host import SEAL,cold_design,expand_design,validate_oom


PARENTS={2:"fa90995d1c106807f50db25362d7fa949a52c5eb82a2bf14ac2c464bc217046b",
         4:"0a8755d3e93f4ee90cd0769628e55feefc8392353638a80df32d1950f0b660cc"}


def paired(a,b,limit):
    need(len(a)==len(b)==4,"incomplete design")
    complete=sum("failure" not in x and "failure" not in y for x,y in zip(a,b,strict=True))
    if complete!=4:
        return dict(complete_pairs=complete,passed=False,gain=None,reason="certified OOM; no time imputation")
    need(len(a)==len(b)==4 and all(len(v["gaps"])==7 and min(v["gaps"])>0 and v["first"]>0 for v in a+b),
         "incomplete request pairs")
    x,y=([v["first"] for v in arr] for arr in (a,b))
    warm=[[gap for v in arr for gap in v["gaps"]] for arr in (a,b)]
    gain=1-mean(y)/mean(x);pairs=[1-new/old for old,new in zip(x,y,strict=True)]
    wr=mean(warm[1])/mean(warm[0]);pr=float(np.quantile(warm[1],.95)/np.quantile(warm[0],.95))
    within=all(v["peak"]<=limit for v in a+b)
    return dict(gain=gain,pairs=pairs,warm_ratio=wr,p95_ratio=pr,within_host=within,
                passed=gain>=.1 and min(pairs)>0 and wr<=1.05 and pr<=1.05 and within)


def phases(step,index,slots):
    report=step["scope"]["cold_profile"]
    frames=[];expected=[];witness=[]
    for n,k,f,_ in step["traffic"]:
        m=index[n]
        need(k==len(WIDTH[m["kind"]]) and f==sum(m["size"]),"not full cold projection")
        expected.append((n,m["size"]))
        for i in range(k):
            body,total=layout(n,m["kind"],*m["shape"],i)
            frames.append([n,i,body])
            if n not in slots:witness.append([total,32*((total+CHUNK-1)//CHUNK)])
    service=cold_service(report["reads"],expected)
    need(len(frames)==480 and len(expected)==224 and [v[:3] for v in report["first"]]==frames and
         [v[:2] for v in report["chunks"]]==witness and all(len(v)==9 and all(type(t) is int and t>=0
         for t in v[3:]) for v in report["first"]) and all(len(v)==3 and v[2]>=0 for v in report["chunks"]),
         "missing first authentication or witness")
    costs=dict(zip(("copy","body_sha","crc","header","frame_sha","compare"),
                   (sum(v[i] for v in report["first"]) for i in range(3,9))))
    costs["witness"]=sum(v[2] for v in report["chunks"])
    costs["other"]=service["verify"]-sum(costs.values())
    need(costs["other"]>=0 and sum(costs.values())+service["read"]<=step["ns"],"overlapping serial intervals")
    return dict(**costs,read=service["read"],frames=len(frames),file=service["bytes"],witness_frames=len(witness))


def verify_auth(receipt,mode,index,slots,cold,traffic,step):
    frames=[];eligible=[];repeat=[]
    for name,k,file,_ in cold:
        sizes=index[name]["size"][:k]
        need(len(sizes)==k and file==sum(sizes),"not all cold frames were demanded")
        frames.extend(sizes)
        if name not in slots:eligible.extend(sizes)
    if step:
        for name,k,file,_ in traffic:
            if not file:continue
            sizes=index[name]["size"][:k]
            need(name not in slots and sum(sizes)==file,"unexpected warm disk demand")
            repeat.extend(sizes)
    expected=dict(mode=mode,frames=len(frames),bytes=sum(frames),admitted=len(eligible),
                  digest_bytes=sum(32*((n+CHUNK-1)//CHUNK) for n in eligible),
                  checked=step*len(repeat),checked_bytes=step*sum(repeat))
    need(receipt==expected,"first/repeat authentication ledger mismatch")


def audit(root,two,four,fixture,manifest,profile,expand_sha=None,auth_parent=None):
    need(not (profile and expand_sha) and (not auth_parent or expand_sha),"incompatible studies")
    if auth_parent:
        from launch_k_wire import KEEP_PARENT,expand_qualified
        native=bounded(auth_parent/"audit.json",KEEP_PARENT)
        need(expand_qualified(native,expand_sha) and native["fixture"]==SEAL,"unqualified native path")
    parents={g:bounded(p/"audit.json",PARENTS[g]) for g,p in ((2,two),(4,four))}
    index=bounded(manifest,MANIFEST)["index"];inventory=packet_inventory(manifest)
    seal=bounded(fixture/"wire-weights/seal.json",SEAL);ids=npfile(fixture/"panel/ids.npy",PANEL)
    cases={};lines=[];groups=set()
    for tag,row,h,arm,g,enabled in (expand_design(auth=bool(auth_parent)) if expand_sha else cold_design(profile)):
        mode=tag.rsplit("-",1)[1];rep=int(tag[1])
        name=f"w{rep}-g2-r{row}-{h}-window" if g==2 else f"n{rep}-g4-r{row}-{h}-layout"
        prev=parents[g]["cases"][name]
        ref=bounded((two if g==2 else four)/"out"/name/"packet/run.json",prev["run"])
        if auth_parent:
            key=f"c{rep}-g{g}-r{row}-{h}-expand";prev=native["cases"][key]
            ref=bounded(auth_parent/"out"/key/"packet/run.json",prev["run"])
        d=root/"out"/tag;s=d/"stream";p=d/"packet"
        if (d/"failure.json").exists():
            need(not profile and not (s/"raw.json").exists(),"conflicting trial status")
            failure=json.loads((d/"failure.json").read_bytes());validate_oom(failure,tag,g)
            need(failure["unit"] not in groups,"duplicate failed scope");groups.add(failure["unit"])
            cases[tag]=dict(failure="oom-kill",evidence=sha256_file(d/"failure.json"))
            lines.extend(["START "+tag,"OOM "+tag]);continue
        raw=json.loads((s/"raw.json").read_bytes());r=json.loads((p/"run.json").read_bytes());cmd=raw["command"]
        for idle in (raw["idle"],r["idle"]):verify_admission(GPU,idle)
        native_expansion=bool(auth_parent) or mode=="expand"
        if auth_parent:
            oldcmd=bounded(auth_parent/"out"/key/"stream/raw.json",prev["wire"])["command"]
            args=list(cmd[:-2]);need(cmd[-2:]==["--native-auth",mode] and
                    Path(args[8]).parts[-2:]==(tag,"packet"),"wrong native authentication client")
            args[8]=oldcmd[8];need(args==oldcmd,"authentication study changed another option")
        else:
            need("--native-auth" not in cmd and (cmd[cmd.index("--cold")+1] if "--cold" in cmd
                    else "expand" if "--expand-lib" in cmd else "base")==mode,"wrong cold study arm")
        need((not native_expansion or cmd[cmd.index("--expand-sha")+1]==expand_sha) and
             ("--window" in cmd)==(g==2) and ("--attention-layout" in cmd)==(g==4) and
             not {"--qkv","--native-rows","--stall-trace"}.intersection(cmd),"wrong client")
        need((raw["gpu"],raw["row"],raw["mode"],raw["panel"],raw["rc"],raw["limit"],raw["swap"],raw["swap_current"],
              raw["client_vram_cap"],raw["cold"]["seal"],raw["cold"]["arm"])==(GPU,row,h,PANEL,0,g<<30,0,0,None,SEAL,"packet")
             and 0<raw["peak"] and raw["filesystem_cold_verified"] and sha256_file(s/"stderr")==raw["stderr"] and
             raw["cgroup"] not in groups,"wrong run envelope")
        ev=dict(v.split() for v in raw["memory_events"].splitlines());need(ev["oom"]==ev["oom_kill"]=="0","OOM")
        groups.add(raw["cgroup"]);check_cold_pages(inventory,seal["packet"],raw["cold"])
        need(sha256_file(p/"scores.npy")==r["scores"] and raw["request"]==encode_request(ids[row].tolist(),8,h),"input or score")
        match_head(r,ref,raw);clock=score_events(raw["launch"],raw["events"],raw["request"],h)
        need(clock==json.loads((s/"scores.json").read_bytes()) and clock["tokens"]==[v["token"] for v in r["steps"]]
             and clock["stop"]==r["stop"]=="horizon" and len(clock["decode_ns"])==7,"invalid live output")
        first=r["steps"][0]
        for i,step in enumerate(r["steps"]):
            expected=[n for n,k,file,u in step["traffic"] if file] if i==0 and mode in ("pipe","both") else []
            need(step["scope"].get("cold_jobs",[])==expected and ("cold_profile" in step["scope"])==(profile and not i),
                 "unexpected prefill read, reorder, profile or later-token speculation")
            expanded=[[n,k] for n,k,_,_ in step["traffic"]] if native_expansion and not i else []
            need(step["scope"].get("expanded",[])==expanded and (not expanded or len(expanded)==224),
                 "unaccounted native prefill projection")
            if auth_parent:
                verify_auth(step["scope"]["auth"],mode,index,r["slots"],first["traffic"],step["traffic"],i)
                need(step["memory"]==ref["steps"][i]["memory"],"changed allocated or reserved GPU memory")
        inc=read_increments(raw["client_io"],9,r["pid"])
        ready=(raw["events"][0][1]-raw["launch"])/1e6
        cases[tag]=c=dict(run=sha256_file(p/"run.json"),wire=sha256_file(s/"raw.json"),scores=r["scores"],
                          first=clock["ttft_ns"]/1e6,ready=ready,forward=first["ns"]/1e6,setup=r["setup_ns"]/1e6,
                          gaps=[v/1e6 for v in clock["decode_ns"]],peak=raw["peak"],reads=inc)
        if profile:c["profile"]=phases(first,index,r["slots"])
        if auth_parent:c.update(first_auth=first["scope"]["auth"],last_auth=r["steps"][-1]["scope"]["auth"])
        lines.extend(["START "+tag,"DONE "+tag])
    original=(root/"runs.log").read_text()
    if (root/"remaining.log").exists():
        head,sep,trace=original.partition("Traceback");tail=(root/"remaining.log").read_text().splitlines()
        if (root/"continued.log").exists():
            guard=root/"guard"/"c0-g2-r1-own-base"
            need(tail[:2]==["RESUME AFTER c0-g2-r1-own-both","START c0-g2-r1-own-base"] and
                 "Traceback" in tail[2] and not (guard/"stream").exists() and not any((guard/"packet").iterdir()) and
                 (guard/"log").read_text().rstrip().endswith("worker is not inside the requested transient no-swap memory envelope"),
                 "not a pre-client rejection")
            tail=(root/"continued.log").read_text().splitlines()
        tag=head.splitlines()[-1].removeprefix("START ")
        need(sep and trace.rstrip().endswith("died with <Signals.SIGTERM: 15>.") and f"/out/{tag}/stream" in trace
             and tail[0]=="RESUME AFTER "+tag and cases[tag].get("failure")=="oom-kill","invalid continuation")
        observed=head.splitlines()+["OOM "+tag]+tail[1:]
    else:observed=original.splitlines()
    need(observed==lines,"missing or reordered request")
    summary={}
    for g in (2,4):
        def rows(m):
            return [cases[f"c{rep}-g{g}-r{row}-{h}-{m}"] for rep in range(1 if profile else 2)
                    for row,h in ((1,"own"),(3,"common"))]
        by=summary[g]={}
        for m in (("serial","parallel") if auth_parent else ("profile",) if profile else ("base","expand") if expand_sha else ("base","sha","pipe","both")):
            v=rows(m)
            if any("failure" in c for c in v):
                by[m]=dict(failed=sum("failure" in c for c in v),planned=len(v),first=None,warm=None)
                continue
            gaps=[z for c in v for z in c["gaps"]]
            by[m]={k:mean(c[k] for c in v) for k in ("first","ready","forward","setup")}
            by[m].update(warm=mean(gaps),p95=float(np.quantile(gaps,.95)),peak=max(c["peak"] for c in v),
                         read_per_warm=mean(z for c in v for z in c["reads"]))
            if profile:by[m].update(phases={k:mean(c["profile"][k] for c in v) for k in v[0]["profile"]})
        if not profile:
            contrasts=(("serial","parallel"),) if auth_parent else (("base","expand"),) if expand_sha else (("base","sha"),("base","pipe"),("base","both"),("sha","both"),("pipe","both"))
            by["contrasts"]={a+":"+b:paired(rows(a),rows(b),g<<30) for a,b in contrasts}
    result=dict(parents=PARENTS,fixture=SEAL,cases=cases,summary=summary,formal_gate=False)
    if expand_sha:result["expand_kernel"]=expand_sha
    if auth_parent:result["native_parent"]=KEEP_PARENT
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","two","four","fixture","manifest"):p.add_argument(n,type=Path)
    p.add_argument("--profile",action="store_true")
    p.add_argument("--expand-sha")
    p.add_argument("--auth-parent",type=Path)
    a=p.parse_args();print(json.dumps(audit(**vars(a)),sort_keys=True,allow_nan=False))
