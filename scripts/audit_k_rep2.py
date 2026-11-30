"""Two more texts at the SSD-bound 2 GiB budget, both greedy and teacher-forced histories."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_k_host import bounded,MANIFEST,GPU,need,npfile,verify_admission,sha256_file,read_score_rows,score_delta
from audit_k_wire import match_head,read_increments
from audit_original_k_requests import PRIMARY
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request,score_events
from harpq.k_requests import PANEL,WIRE
from harpq.k_spin import warm_cpu
from k_wire_weights import packet_inventory,q4_inventory
from launch_k_wire import replicate_pairs,KEEP_PARENT,expand_qualified
from launch_k_host import SEAL


def compare(ref,candidate):
    if len(ref)!=8 or len(candidate)!=8:raise ValueError("eight paired requests required")
    if any(len(v["gaps"])!=7 for v in ref+candidate):return dict(warm_pass=False,passed=False,reason="short horizon")
    a,b=(np.asarray([v["gaps"] for v in rows],dtype="d") for rows in (ref,candidate))
    if not np.isfinite([a,b]).all() or min(a.min(),b.min())<=0:raise ValueError("invalid decode interval")
    pairs=1-b.mean(1)/a.mean(1);gain=float(1-b.mean()/a.mean())
    ttft=[float(np.mean([v["first"] for v in rows])) for rows in (ref,candidate)]
    def stats(x):return [float(x.mean()),float(np.median(x)),float(np.quantile(x,.95))]
    ok=all(v["ok"] and v["peak"]<=2<<30 for v in ref+candidate)
    old,new=stats(a),stats(b)
    warm=ok and np.all(pairs>0) and gain>=.10
    return dict(ref_ms=old,packet_ms=new,first_ms=ttft,pairs=pairs.tolist(),gain=gain,warm_pass=bool(warm),
                passed=bool(warm and new[2]<=1.05*old[2] and ttft[1]<=1.05*ttft[0]))


def audit(root,previous,prior,fixture,manifest):
    model=bounded(manifest,MANIFEST);old=bounded(prior/"audit.json",PRIMARY)
    frozen=bounded(previous/"audit.json",KEEP_PARENT);kernel=frozen["expand_kernel"]
    need(expand_qualified(frozen,kernel) and frozen["fixture"]==SEAL,"unqualified parent")
    seal=bounded(fixture/"wire-weights/seal.json",SEAL);ids=npfile(prior/"panel/ids.npy",PANEL)
    need(np.array_equal(ids,npfile(fixture/"panel/ids.npy",PANEL)),"different request fixtures")
    inventory={"packet":packet_inventory(manifest),"q4":q4_inventory()}
    records={};lines=[];scopes=set();hashes={}
    for tag,row,h,arm,g in replicate_pairs():
        d=root/"wire"/tag;s=d/"stream";r=json.loads((s/"raw.json").read_bytes());cmd=r["command"]
        lines+=["START "+tag,"DONE "+tag];expected=encode_request(ids[row].tolist(),8,h)
        verify_admission(GPU,r["idle"]);need((r["gpu"],r["mode"],r["row"],r["panel"],r["request"],r["rc"],
             r["limit"],r["swap"],r["swap_current"],r["filesystem_cold_verified"],r["client_vram_cap"])==
             (GPU,h,row,PANEL,expected,0,2<<30,0,0,True,None),"invalid envelope")
        need(r["cold"]["arm"]==arm and r["cold"]["seal"]==SEAL and sha256_file(s/"stderr")==r["stderr"],"invalid cold proof")
        check_cold_pages(inventory[arm],seal[arm],r["cold"])
        need(r["cgroup"].startswith("run-") and r["cgroup"] not in scopes and r["peak"]>0,"not isolated")
        scopes.add(r["cgroup"]);events=dict(l.split() for l in r["memory_events"].splitlines())
        need(events["oom"]==events["oom_kill"]=="0","OOM in trial")
        clock=score_events(r["launch"],r["events"],expected,h)
        need(clock==json.loads((s/"scores.json").read_bytes()),"changed consumer clock")
        req=old["requests"][f"r{row}-{h}"];ok=clock["tokens"]==req["control" if arm=="q4" else "candidate"]
        reads=read_increments(r["client_io"],len(r["events"]));cpu=warm_cpu(r["spin"],"default",r["client_io"][0][0])
        more={}
        if arm=="q4":need(cmd[-4:]==["14","16","0","--wire-"+h] and "offloaded 14/33 layers to GPU" in (s/"stderr").read_text(),"changed hybrid control")
        else:
            p=d/"packet";v=json.loads((p/"run.json").read_bytes());verify_admission(GPU,v["idle"])
            need("--window" in cmd and "--expand-lib" in cmd and cmd[cmd.index("--expand-sha")+1]==kernel and
                 not {"--cold","--ffn","--stage-budget","--attention-layout","--island","--native-rows","--qkv","--stall-trace"}.intersection(cmd),"changed 2 GiB path")
            name=f"r{row}-{h}-2-ahead";base=prior/"out"/name
            truth=bounded(base/"run.json",old["cases"][name]["raw"])
            sc=read_score_rows(p/"scores.npy",v["scores"],32);target=read_score_rows(base/"scores.npy",truth["scores"],32)
            need(v["row"]==row and v["history"]==h and v["prompt"]==truth["prompt"]==ids[row,:16].tolist() and
                 v["stop"]==clock["stop"] and [u["input"] for u in v["steps"]]==clock["last_inputs"] and
                 [u["token"] for u in v["steps"]]==clock["tokens"]==sc.argmax(1).tolist(),"wrong model request or emissions")
            delta=score_delta(sc,target,clock["last_inputs"],[u["input"] for u in truth["steps"]])
            ok=ok and not delta["outside"] and delta["rows"]==8
            need(v["scores"]==hashes.setdefault((row,h),v["scores"]),"nondeterministic scores")
            # Weight demand and placement are independent of token ID in this frozen *dense* graph.
            n=f"c{tag[1]}-g2-r{1 if h=='own' else 3}-{h}-expand"
            route=bounded(previous/"out"/n/"packet/run.json",frozen["cases"][n]["run"])
            template=route|dict(scores=v["scores"],row=row,history=h,prompt=v["prompt"],stop=clock["stop"],
                        steps=[b|dict(input=a["input"],token=a["token"]) for a,b in zip(v["steps"],route["steps"])])
            match_head(v,template,r)
            for a,b in zip(v["steps"],template["steps"],strict=True):
                need(a["scope"].get("expanded",[])==b["scope"].get("expanded",[]),"changed prefill")
            more=dict(run=sha256_file(p/"run.json"),scores=v["scores"],delta=delta,
                      weight_bytes=[[sum(u[i] for u in step["traffic"]) for i in (2,3)] for step in v["steps"]])
        records[tag]=dict(wire=sha256_file(s/"raw.json"),peak=r["peak"],first=clock["ttft_ns"]/1e6,
                          gaps=[v/1e6 for v in clock["decode_ns"]],ready=(r["events"][0][1]-r["launch"])/1e6,
                          last=(r["events"][-1][1]-r["launch"])/1e6,read=reads,cpu_ms=cpu,ok=bool(ok),**more)
    need(lines==(root/"wire.log").read_text().splitlines(),"incomplete/reordered series")
    def group(arm):return [records[f"v{j}-g2-r{row}-{h}-{arm}"] for j in (0,1) for row in (0,2) for h in ("common","own")]
    a,b=group("q4"),group("packet");summary=compare(a,b)
    for m,gp in (("q4",a),("packet",b)):
        summary[m]=dict(mean_read=float(np.mean([v["read"] for v in gp])),peak=max(v["peak"] for v in gp),
                        ready_ms=float(np.mean([v["ready"] for v in gp])),last_ms=float(np.mean([v["last"] for v in gp])),
                        correct=sum(v["ok"] for v in gp))
    return dict(primary=KEEP_PARENT,fixture=SEAL,control=WIRE,records=records,summary=summary,formal_gate=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","previous","prior","fixture","manifest"):p.add_argument(n,type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
