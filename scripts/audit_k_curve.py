"""Replay all 16 consumer clocks, early stops, packet bills, and full-history GPU oracle scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_k_host import read_score_rows, score_delta
from audit_k_tail import CERT, GPU, MANIFEST, bounded, need, npfile, sha256_file, verify_admission
from audit_k_wire import match_head, read_increments
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request, score_events
from harpq.k_curve import crossover
from harpq.k_requests import PANEL, WIRE
from harpq.k_spin import warm_cpu
from k_wire_weights import packet_inventory, q4_inventory
from launch_k_wire import (AUTH_PRIMARY, AUTH_SHORT, CURVE_PARENT, LONG_WIRE, SEAL,
                           auth_curve_qualified, curve_qualified, replicate_pairs)


def load(p):return json.loads(p.read_bytes())


def vocab_rows(n):
    if type(n)!=int or not 1<=n<=48:raise ValueError("invalid number of actual selections")
    # Lookup: one row per consumed ID, peak 16. Head: prefill once in 128-row chunks, then fused.
    return [[16+n-1,16],[32000,128]]


def common_steps(actual, reference):
    return next((i for i,(a,b) in enumerate(zip(actual,reference)) if a!=b),min(len(actual),len(reference)))


def budget_result(records):
    over={k:r["peak"]-(2<<30) for k,r in records.items() if r["peak"]>2<<30}
    return dict(within_all_peaks=not over,over_bytes=over)


def packet_check(d,prev,short,cmd,oldcmd,r,c,ids,oracle,key,root,auth_index=None):
    p=d/"packet";v=load(p/"run.json");base=bounded(prev/"packet/run.json",short["run"])
    # The only permitted command changes are the output destination and the opt-in horizon.
    args=list(cmd);need(args.count("--curve48")==1,"unqualified long request");args.remove("--curve48")
    expected_cmd=list(oldcmd)
    need(Path(args[8]).parts[-3:]==("wire",d.name,"packet"),"wrong packet output")
    if auth_index is not None:
        expected_cmd[expected_cmd.index("--fresh-history")+1]=r["mode"]
    else:need(Path(oldcmd[8]).parts[-3:]==Path(args[8]).parts[-3:],"changed short output identity")
    args[8]=oldcmd[8];need(args==expected_cmd,"changed packet path or kernel")
    verify_admission(GPU,v["idle"]);s=read_score_rows(p/"scores.npy",v["scores"],48)
    orig=read_score_rows(prev/"packet/scores.npy",short["scores"],32)
    count=common_steps(c["last_inputs"],[v["input"] for v in base["steps"]])
    need(len(orig)==8 and count>0 and (count==8 or base["history"]!=r["mode"]) and
         np.array_equal(s[:count].view("u4"),orig[:count].view("u4")),"changed comparable short scores")
    need(v["prompt"]==ids[:16].tolist() and v["stop"]==c["stop"] and c["tokens"]==s.argmax(1).tolist()
         and c["tokens"]==[b["token"] for b in v["steps"]] and c["last_inputs"]==[b["input"] for b in v["steps"]],
         "different scores, fed IDs or emissions")
    steps=[]
    for i,step in enumerate(v["steps"]):
        frozen=base["steps"][min(i,7)]
        steps.append(frozen|dict(input=c["last_inputs"][i],token=c["tokens"][i],kv=(16+i)*262144,head=[i,32000,0]))
        need(step["scope"].get("expanded",[])==frozen["scope"].get("expanded",[]),"different prefill policy")
        if auth_index is not None:
            from audit_k_cold import verify_auth
            verify_auth(step["scope"]["auth"],"parallel",auth_index,v["slots"],v["steps"][0]["traffic"],step["traffic"],i)
    need(base["rows"]==vocab_rows(len(orig)),"short auxiliary row ledger")
    match_head(v,base|dict(history=r["mode"],scores=v["scores"],stop=v["stop"],steps=steps,rows=vocab_rows(len(s))),r)
    rec=oracle["files"][key];truth=read_score_rows(root/"oracle"/(key+".npy"),rec["file"],48)
    seq=v["prompt"]+c["last_inputs"][1:]
    need(rec["seq"]==seq and rec["bill"]==[4187357184,4185391104] and truth.shape==s.shape,"replay history or graph")
    delta=score_delta(s,truth,seq[15:],seq[15:])
    delta["argmax_diff"]=int(np.count_nonzero(s.argmax(1)!=truth.argmax(1)))
    return dict(run=sha256_file(p/"run.json"),scores=v["scores"],delta=delta,
                cold_bill=[sum(u[i] for u in steps[0]["traffic"]) for i in (2,3)],
                warm_bill=[sum(u[i] for u in steps[1]["traffic"]) for i in (2,3)] if len(steps)>1 else None)


def paired(records,rows=(0,2)):
    pairs={};gaps={"packet":[],"q4":[]};reads={"packet":[],"q4":[]}
    milestones={};ends={"own":[],"common":[]}
    for j in (0,1):
        for row in rows:
            for h in ("common","own"):
                tag=f"v{j}-g2-r{row}-{h}";p,b=[records[f"{tag}-{arm}"] for arm in gaps]
                x,y=p["arrival_ns"],b["arrival_ns"];first,last,n=crossover(x,y)
                pred=next((i for i,(s,t) in enumerate(zip(p["tokens"],b["tokens"]),1) if s!=t),None)
                dt=[np.diff(t[:n])/1e6 for t in (x,y)]
                gain=float(1-dt[0].mean()/dt[1].mean()) if n>1 else None
                for (arm,rec),g in zip((("packet",p),("q4",b)),dt):
                    gaps[arm].extend(g);reads[arm].extend(rec["read"][:n-1])
                pairs[tag]=dict(first=first,through_last=last,n=n,counts=[len(x),len(y)],stop=[p["stop"],b["stop"]],
                                first_prediction_difference=pred,warm_gain=gain)
                for i in (1,8,16,32,48):
                    if i<=n:milestones.setdefault(i,[]).append([x[i-1]/1e9,y[i-1]/1e9])
                if n==48:ends[h].append([x[-1]/1e9,y[-1]/1e9])
    def arrival_stat(a):
        if not a:return dict(n=0,wins=0,mean_s=None)
        t=np.array(a);return dict(n=len(t),wins=int((t[:,0]<t[:,1]).sum()),mean_s=t.mean(0).tolist())
    table={i:arrival_stat(a) for i,a in milestones.items()}
    histories={h:dict(end_48=arrival_stat(a)) for h,a in ends.items()}
    stats={k:dict(intervals=len(t),mean_ms=float(np.mean(t)),p50_ms=float(np.median(t)),p95_ms=float(np.quantile(t,.95)),
                  guest_bytes=float(np.mean(reads[k]))) for k,t in gaps.items()}
    g=1-stats["packet"]["mean_ms"]/stats["q4"]["mean_ms"]
    valid=all(v.get("delta",{}).get("outside",0)==0 and v.get("delta",{}).get("argmax_diff",0)==0
              for v in records.values())
    warm=bool(valid and g>=.10 and all(v["warm_gain"] is not None and v["warm_gain"]>0 for v in pairs.values()))
    return dict(pairs=pairs,milestones=table,histories=histories,warm=stats,warm_gain=g,score_pass=valid,warm_pass=warm,
                wins_at_48=bool(valid and table.get(48,{}).get("wins")==8),
                short_gate=bool(warm and table[1]["mean_s"][0]<=1.05*table[1]["mean_s"][1]
                                and stats["packet"]["p95_ms"]<=1.05*stats["q4"]["p95_ms"]))


def audit(root,previous,fixture,manifest,auth_curve=False):
    if auth_curve:
        old=bounded(previous/"wire-audit.json",AUTH_SHORT);need(auth_curve_qualified(old),"short parallel gate")
        internal=bounded(previous/"audit.json",AUTH_PRIMARY)
    else:
        old=bounded(previous/"audit.json",CURVE_PARENT);need(curve_qualified(old),"short gate")
    seal=bounded(fixture/"wire-weights/seal.json",SEAL);ids=npfile(fixture/"panel/ids.npy",PANEL)
    index=bounded(manifest,MANIFEST)["index"];inv={"packet":packet_inventory(manifest),"q4":q4_inventory()}
    oracle=load(root/"oracle/proof.json");verify_admission(GPU,oracle["idle"])
    need([oracle[k] for k in ("gpu","manifest","cert","panel","method")]==
         [GPU,MANIFEST,CERT,PANEL,"full causal FP32; dense vocabulary; no KV"],"wrong score oracle")
    need((root/"binaries.sha256").read_text().splitlines()==[WIRE+"  wire-short",LONG_WIRE+"  wire-long"],"control builds")
    records={};groups=set();repeat={};lines=[]
    for tag,row,h,arm,_ in replicate_pairs(auth_curve):
        lines.extend(["START "+tag,"DONE "+tag]);req=encode_request(ids[row].tolist(),48,h);key=f"r{row}-{h}"
        d=root/"wire"/tag;sw=d/"stream";r=load(sw/"raw.json");cmd=r["command"];prev=previous/"wire"/tag
        oldh=h
        if auth_curve:
            oldh={1:"own",3:"common"}[row];prefix=f"w{tag[1]}-g2-r{row}-{oldh}-{arm}"
            short=old["records"][prefix];prev=previous/"wire"/prefix
            o=bounded(prev/"stream/raw.json",short["raw"])
        else:
            short=old["records"][tag];o=bounded(prev/"stream/raw.json",short["wire"])
        frozen=score_events(o["launch"],o["events"],encode_request(ids[row].tolist(),8,oldh),oldh)
        verify_admission(GPU,r["idle"]);need((r["gpu"],r["mode"],r["row"],r["panel"],r["request"],r["rc"],r["limit"],
              r["swap"],r["swap_current"],r["filesystem_cold_verified"],r["client_vram_cap"])==
              (GPU,h,row,PANEL,req,0,2<<30,0,0,True,None),"invalid envelope")
        need(r["cold"]["arm"]==arm and r["cold"]["seal"]==SEAL and sha256_file(sw/"stderr")==r["stderr"],"invalid cold receipt")
        check_cold_pages(inv[arm],seal[arm],r["cold"])
        need(r["cgroup"].startswith("run-") and r["cgroup"] not in groups and r["peak"]>0 and
             (auth_curve or r["peak"]<=r["limit"]),"invalid RAM scope")
        groups.add(r["cgroup"]);events=dict(l.split() for l in r["memory_events"].splitlines())
        need(events["oom"]==events["oom_kill"]=="0","OOM in trial")
        c=score_events(r["launch"],r["events"],req,h);need(c==load(sw/"scores.json"),"changed consumer records")
        nshort=common_steps(c["last_inputs"],frozen["last_inputs"])
        need(nshort>0 and (nshort==8 or oldh!=h) and c["tokens"][:nshort]==frozen["tokens"][:nshort],"different frozen prefix")
        times=[t-r["launch"] for _,t in r["events"][1:]];n=len(times);more={}
        ticks=warm_cpu(r["spin"],"default",r["client_io"][0][0],count=n+1)
        read=read_increments(r["client_io"],n+1)
        if arm=="packet":
            if auth_curve:
                parent_tag=f"c{tag[1]}-g2-r{row}-{oldh}-parallel"
                prev=previous/"out"/parent_tag;short=internal["cases"][parent_tag]
            more=packet_check(d,prev,short,cmd,o["command"],r,c,ids[row],oracle,key,root,index if auth_curve else None)
            if tag.startswith("v0-"):need(oracle["files"][key]["raw"]==sha256_file(sw/"raw.json"),"oracle source")
        else:
            need(cmd[1:]==o["command"][1:-1]+["--wire-"+h] and Path(cmd[0]).name=="wire-long"
                 and "offloaded 14/33 layers to GPU" in (sw/"stderr").read_text(),"different control")
        ident=[c["tokens"],c["last_inputs"],c["stop"],more.get("scores")]
        need(repeat.setdefault((row,h,arm),ident)==ident,"nondeterministic output or stop")
        records[tag]=dict(raw=sha256_file(sw/"raw.json"),arrival_ns=times,tokens=c["tokens"],stop=c["stop"],peak=r["peak"],
                          cpu_ms=ticks,read=read,**more)
    need((root/"wire.log").read_text().splitlines()==lines,"incomplete or reordered series")
    summary=paired(records,(1,3) if auth_curve else (0,2))
    if auth_curve:
        summary.update(budget_result(records))
        summary["end_win_within_host_peaks"]=summary["wins_at_48"] and summary["within_all_peaks"]
        summary["short_gate"] &= summary["within_all_peaks"]
    return dict(short=AUTH_SHORT if auth_curve else CURVE_PARENT,fixture=SEAL,control=LONG_WIRE,oracle=sha256_file(root/"oracle/proof.json"),
                records=records,summary=summary,certified_total_vram=False,publication_verdict=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","previous","fixture","manifest"):p.add_argument(n,type=Path)
    p.add_argument("--auth-curve",action="store_true")
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
