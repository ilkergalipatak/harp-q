"""Replay user clocks, prefix/placement/activation ledgers and comparable full-vocabulary scores."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit_anchor_wire import read_score_rows
from audit_k_tail import bounded, npfile, MANIFEST, need, GPU, verify_admission, sha256_file
from audit_k_transfer import host
from audit_original_k_requests import PRIMARY
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request, score_events
from harpq.k_requests import KERNEL, PANEL
from harpq.k_transfer import gains
from k_wire_weights import packet_inventory
from launch_k_host import design, head_design, SEAL, ARMS


def score_delta(got, ref, inputs, reference_inputs):
    n=0
    for a,b in zip(inputs,reference_inputs):
        if a!=b:break
        n+=1
    need(n>0,"no comparable prefix")
    diff=np.abs(got[:n].astype("d")-ref[:n])
    return dict(rows=n,outside=int((diff>(.002+.002*np.abs(ref[:n].astype("d")))).sum()),
                max_abs=float(diff.max()))


def check_call(call,key,shape):
    need(len(call)==6 and call[:3]==[key,4*shape[1],4*shape[0]]
         and all(type(v) is int and v>0 for v in call[3:]),"invalid CPU activation or time receipt")


def check_head(step,enabled,i):
    need((step.get("head")==[i,32000,0]) if enabled else ("head" not in step),
         "incorrect cumulative fused head, dense row or lookup count")


def common_nll(history,scores,gold):
    from harpq.mistral_quality import token_losses
    return float(token_losses(scores[None],gold[None]).mean()) if history=="common" else None


def head_summary(cases,trials,mats):
    result={}
    for g in (2,4):
        by={}
        for tag,row,h,arm,budget,enabled in trials:
            if budget==g:by[tag.split("-")[0],row,"head" if enabled else arm]=tag
        keys=[(rep,row) for rep in ("d0","d1") for row in (1,3)]
        results={}
        for label,ctrl,cand in (("host","pair","host-q8x2"),("head","host-q8x2","head"),("combined","pair","head")):
            pairs=[(by[rep,row,ctrl],by[rep,row,cand]) for rep,row in keys]
            base=[cases[a]["warm"] for a,b in pairs];new=[cases[b]["warm"] for a,b in pairs]
            clock=gains(base,new) if all(len(v)==7 for v in base+new) else None
            deltas=[]
            for a,b in pairs:
                aa,bb=cases[a],cases[b]
                delta=score_delta(mats[b],mats[a],bb["inputs"],aa["inputs"])
                deltas.append(dict(**delta,same=bb["tokens"]==aa["tokens"]))
                if ctrl=="host-q8x2":need(aa["bytes"]==bb["bytes"],"head changed model/activation traffic")
            allcases=[cases[k] for pair in pairs for k in pair]
            parity=all(d["rows"]==8 and d["same"] and not d["outside"] for d in deltas)
            reference=all(c["delta"]["rows"]==8 and c["same"] and not c["delta"]["outside"] for c in allcases)
            memory=all(c["peak"]<=g<<30 for c in allcases)
            results[label]=dict(clock=clock,paired=deltas,parity=parity,reference=reference,
                                within_host=memory,passed=bool(clock and clock["passed"] and parity and reference and memory))
        result[g]=results
    return result


def audit(root,previous,prior,manifest,sha,correction=False,heads=False):
    index=bounded(manifest,MANIFEST)["index"]; meta=bounded(previous/"wire-weights/seal.json",SEAL)
    inventory=packet_inventory(manifest); old=bounded(prior/"audit.json",PRIMARY)
    panel=npfile(prior/"panel/ids.npy",PANEL); groups=set(); cases={}; lines=[]
    trials=list(head_design() if heads else ((*v,4,False) for v in design(correction)))
    mats={}
    for tag,row,h,arm,g,enabled in trials:
        lines.extend(["START "+tag,"DONE "+tag])
        key=f"r{row}-{h}-{g}-ahead"; refp=prior/"out"/key
        ref=bounded(refp/"run.json",old["cases"][key]["raw"])
        orig=read_score_rows(refp/"scores.npy",ref["scores"],32)
        d=root/"out"/tag; s=d/"stream"; p=d/"packet"
        raw=json.loads((s/"raw.json").read_bytes()); r=json.loads((p/"run.json").read_bytes())
        for idle in (raw["idle"],r["idle"]):verify_admission(GPU,idle)
        need(raw["rc"]==0 and raw["command"][raw["command"].index("--arm")+1]==arm and
             raw["stderr"]==sha256_file(s/"stderr") and raw["gpu"]==GPU and raw["panel"]==PANEL and
             (raw["limit"],raw["swap"],raw["swap_current"],raw["client_vram_cap"])==(g<<30,0,0,None)
             and 0<raw["peak"] and (heads or raw["peak"]<=raw["limit"]) and raw["filesystem_cold_verified"] and
             ("--fused-head" in raw["command"])==enabled and
             raw["cgroup"]==r["scope"] and r["scope"] not in groups,"wire envelope")
        groups.add(r["scope"])
        mem={k:int(v) for k,v in (l.split() for l in raw["memory_events"].splitlines())}
        need(not mem["oom"] and not mem["oom_kill"],"cgroup failure")
        check_cold_pages(inventory,meta["packet"],raw["cold"])
        need((raw["cold"]["seal"],raw["cold"]["arm"])==(SEAL,"packet"),"cold arm")
        need(raw["request"]==encode_request(panel[row].tolist(),8,h) and (raw["mode"],raw["row"])==(h,row),"request")
        clock=score_events(raw["launch"],raw["events"],raw["request"],h)
        scores=read_score_rows(p/"scores.npy",r["scores"],32); steps=r["steps"]
        need(clock==json.loads((s/"scores.json").read_bytes()) and clock["tokens"]==scores.argmax(1).tolist()
             ==[v["token"] for v in steps] and clock["stop"]==r["stop"] and 1<=len(steps)<=8,"wire tokens")
        need(all(r[k]==ref[k] for k in ("gpu","mode","gib","row","cal","cert","seal","history","prompt","empty",
                                         "slots","extra","aux","storage")),"changed fixture or placement")
        need(r["rows"]==[[15+len(steps),16],[32000*(1 if enabled else len(steps)),128]],"wrong vocabulary coverage")
        need((arm!="pair" or r["scores"]==ref["scores"]) and np.array_equal(scores[0],orig[0]),"changed prefill")
        receipts=[];io=[]
        for i,v in enumerate(steps):
            b=ref["steps"][i]; sc=v["scope"]; tr=sc["transfer"]
            check_head(v,enabled,i)
            need(all(v[k]==b[k] for k in ("occupied","sources","kv","count")) and
                 (host(sc,g) or (heads and sc["limit"]==g<<30 and 0<sc["peak"]<=raw["peak"]
                                 and sc["swap"]==0 and not(sc["events"]["oom"] or sc["events"]["oom_kill"]))),"placement/host")
            want_input=r["prompt"][-1] if i==0 else (int(panel[row,15+i]) if h=="common" else steps[i-1]["token"])
            need(v["input"]==want_input and sc["kernel"]==KERNEL,"wrong input or kernel")
            tv=b["traffic"]; names=[t[0] for t in tv]
            cpu=[n for n,src in zip(names,b["sources"],strict=True) if i and arm!="pair"
                 and src=="ram" and n.split(".")[2] in ("ffn_up","ffn_gate","ffn_down")]
            expected=[[n,k,f,0 if n in cpu else u] for n,k,f,u in tv]
            need(expected==v["traffic"] and sc["dense"]==([] if i else names) and
                 sc["fused"]==([n for n in names if n not in cpu] if i else []) and
                 tr["uploads"]==([t[0] for t in expected if t[3]] if i else []) and
                 tr["slot_bytes"]==({2:33030144,4:48168960}[g] if i else 0),"incorrect weight transfer or compute")
            calls=tr.get("host",[])
            if arm!="pair":need((tr["host_mode"],tr["host_sha"])==(arm[5:],sha),"wrong CPU binary")
            for call,n in zip(calls,cpu,strict=True):check_call(call,n,index[n]["shape"])
            file=sum(t[2] for t in expected); fetched=v["io"][1]-v["io"][0]
            need(fetched>=file and (heads or not i or fetched==file==0),"underreported file reads")
            io.append([file,fetched])
            if i:
                receipts.append([len(cpu),sum(t[3] for t in expected),
                                 *[sum(c[j] for c in calls) for j in range(1,6)]])
        delta=score_delta(scores,orig,[t["input"] for t in steps],[t["input"] for t in ref["steps"]])
        same=clock["tokens"]==[s["token"] for s in ref["steps"]]
        cases[tag]=dict(wire=sha256_file(s/"raw.json"),run=sha256_file(p/"run.json"),scores=r["scores"],
                        warm=[v/1e6 for v in clock["decode_ns"]],first=clock["ttft_ns"]/1e6,
                        peak=raw["peak"],torch_peak=r["final"][1],stop=clock["stop"],delta=delta,same=same,receipts=receipts)
        if heads:
            mats[tag]=scores
            cases[tag].update(inputs=clock["last_inputs"],tokens=clock["tokens"],io=io,
                              bytes=[c[:4] for c in receipts],max_events=mem["max"],
                              target_nll=common_nll(h,scores,panel[row,16:16+len(steps)]))
    need((root/"runs.log").read_text().splitlines()==lines,"incomplete series")
    if heads:
        return dict(primary=PRIMARY,host_sha=sha,summary=head_summary(cases,trials,mats),cases=cases,total_vram_gate=False)
    summary={}
    for arm in (("pair","host-q8x2") if correction else ARMS):
        rr=[cases[tag] for tag,_,_,a,_,_ in trials if a==arm]; bb=[cases[tag] for tag,_,_,a,_,_ in trials if a=="pair"]
        # Design iterates matching rep/row order independently of arm order.
        ok=all(len(v["warm"])==7 for v in rr)
        clock=gains([v["warm"] for v in bb],[v["warm"] for v in rr]) if ok else None
        rows=[t for v in rr for t in v["receipts"]]
        need(rows and all(t[:4]==rows[0][:4] for t in rows),"inconsistent byte ledger")
        parity=all(v["same"] and v["delta"]["outside"]==0 and v["delta"]["rows"]==8 for v in rr)
        summary[arm]=dict(clock=clock,parity=parity,all_same=all(v["same"] for v in rr),
                          passed=bool(parity and clock and clock["passed"]),first=float(np.mean([v["first"] for v in rr])),
                          peak=max(v["peak"] for v in rr),torch_peak=max(v["torch_peak"] for v in rr),
                          max_abs=max(v["delta"]["max_abs"] for v in rr),outside=sum(v["delta"]["outside"] for v in rr),
                          ledger=rows[0][:4],host_ms=(np.mean([v[4:] for v in rows],axis=0)/1e6).tolist())
    return dict(summary=summary,cases=cases,primary=PRIMARY,host_sha=sha,total_vram_gate=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","previous","prior","manifest"):p.add_argument(n,type=Path)
    p.add_argument("sha");group=p.add_mutually_exclusive_group()
    group.add_argument("--correction",action="store_true");group.add_argument("--heads",action="store_true");a=p.parse_args()
    print(json.dumps(audit(a.root,a.previous,a.prior,a.manifest,a.sha,a.correction,a.heads),allow_nan=False,sort_keys=True))
