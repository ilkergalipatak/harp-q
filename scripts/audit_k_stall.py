"""Reconcile cold and warm trace events or uninstrumented paired requests against sealed scores."""
import argparse
import json
from pathlib import Path
from statistics import mean

from audit_k_host import bounded, MANIFEST, need, GPU, verify_admission, sha256_file
from audit_k_wire import match_head_state
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import score_events
from harpq.k_stall import account,cold_service
from harpq.k_transfer import gains, overlap_ms
from k_wire_weights import packet_inventory
from launch_k_host import SEAL, stall_design, window_design
from launch_k_wire import HEAD_PRIMARY as PRIMARY


def phase(step,index,i):
    t=step["scope"]["transfer"]
    frames,jobs,stats=t["frames"],t["jobs"],t["ahead"]
    expected=[(n,index[n]["size"][:k]) for n,k,b,_ in step["traffic"] if b]
    w=t["witness"]
    if not i:
        need(not jobs and not stats["wait_ns"] and not w["checked"] and len(expected)==224,"invalid cold trace")
        return cold_service(frames,expected)
    a=account(frames,jobs,expected)
    need((w["admitted"],w["checked"],w["checked_bytes"])==(a["frames"],i*a["frames"],i*a["bytes"])
         and stats["names"]==[v[0] for v in jobs] and stats["wait_ns"]==a["wait"]
         and stats["work_ns"]==sum(end-start for _,start,end,_,_ in jobs)
         and stats["hidden_ns"]==sum(max(0,min(end,demand)-start) for _,start,end,demand,_ in jobs)
         and a["wait"]<=step["ns"] and len(t["copy"])==len(t["uploads"])
         and len(t["gemv"])==1+len(step["scope"]["fused"]),"inconsistent demand, frame or device ledger")
    a["cuda_overlap_ms"]=overlap_ms(t["copy"],t["gemv"])
    for k in ("copy","gemv"):a[k+"_ms"]=sum(b-a for a,b in t[k])
    return a


def audit(root,previous,fixture,manifest,window):
    head=bounded(previous/"audit.json",PRIMARY)
    index=bounded(manifest,MANIFEST)["index"]
    meta=bounded(fixture/"wire-weights/seal.json",SEAL)
    inventory=packet_inventory(manifest)
    groups=set();cases={};lines=[]
    for tag,row,h,arm,g,_ in (window_design() if window else stall_design()):
        ref=f"d{tag[1]}-g{g}-r{row}-{h}-host-q8x2-head"
        prev=head["cases"][ref]
        prior=bounded(previous/"out"/ref/"packet/run.json",prev["run"])
        d=root/"out"/tag;s=d/"stream";p=d/"packet"
        raw=json.loads((s/"raw.json").read_bytes());r=json.loads((p/"run.json").read_bytes())
        for idle in (raw["idle"],r["idle"]):verify_admission(GPU,idle)
        oldwire=bounded(previous/"out"/ref/"stream/raw.json",prev["wire"])
        command=raw["command"]
        need(("--window" in command)==(window and tag.endswith("-window")) and
             ("--stall-trace" in command)==(not window) and raw["rc"]==0 and
             raw["gpu"]==GPU and raw["filesystem_cold_verified"] and
             (raw["cold"]["seal"],raw["cold"]["arm"])==(SEAL,"packet") and
             (raw["limit"],raw["swap"],raw["swap_current"],raw["client_vram_cap"])==(g<<30,0,0,None) and
             0<raw["peak"] and raw["stderr"]==sha256_file(s/"stderr") and
             all(raw[k]==oldwire[k] for k in ("panel","request","row","mode")),"wire or admission mismatch")
        check_cold_pages(inventory,meta["packet"],raw["cold"])
        ev=dict(l.split() for l in raw["memory_events"].splitlines())
        need(ev["oom"]==ev["oom_kill"]=="0" and r["scope"] not in groups,"memory or process reuse")
        groups.add(r["scope"]);match_head_state(r,prior,raw)
        clock=score_events(raw["launch"],raw["events"],raw["request"],h)
        need(sha256_file(p/"scores.npy")==r["scores"] and clock==json.loads((s/"scores.json").read_bytes())
             and clock["tokens"]==prev["tokens"] and clock["stop"]=="horizon" and len(clock["decode_ns"])==7,
             "score or emission mismatch")
        case=dict(raw=sha256_file(s/"raw.json"),run=sha256_file(p/"run.json"),scores=r["scores"],gib=g,
                  peak=raw["peak"],first_ms=clock["ttft_ns"]/1e6,gaps_ms=[v/1e6 for v in clock["decode_ns"]])
        if not window:
            steps=[phase(v,index,i) for i,v in enumerate(r["steps"])]
            case.update(cold=steps[0],warm=steps[1:])
        cases[tag]=case;lines.extend(["START "+tag,"DONE "+tag])
    need((root/"runs.log").read_text().splitlines()==lines,"incomplete or reordered series")
    if window:
        base=[v for k,v in cases.items() if k.endswith("-base")]
        cand=[cases[k[:-4]+"window"] for k in cases if k.endswith("-base")]
        clock=gains([v["gaps_ms"] for v in base],[v["gaps_ms"] for v in cand])
        summary=dict(clock=clock,within_host=all(v["peak"]<=2<<30 for v in [*base,*cand]),
                     base_ttft_ms=mean(v["first_ms"] for v in base),new_ttft_ms=mean(v["first_ms"] for v in cand))
        summary["diagnostic_pass"]=clock["passed"] and summary["within_host"]
    else:
        summary={}
        for g in (2,4):
            rows=[v for v in cases.values() if v["gib"]==g]
            warm=[w for v in rows for w in v["warm"]]
            summary[g]=dict(warm={k:mean(v[k] for v in warm) for k in warm[0]},
                            cold={k:mean(v["cold"][k] for v in rows) for k in rows[0]["cold"]},
                            peak=max(v["peak"] for v in rows),first_ms=mean(v["first_ms"] for v in rows),
                            arrival_ms=mean(w for v in rows for w in v["gaps_ms"]))
    result=dict(primary=PRIMARY,fixture=SEAL,cases=cases,summary=summary,publication_gate=False)
    if window:result["host_sha"]=head["host_sha"]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","previous","fixture","manifest"):p.add_argument(n,type=Path)
    p.add_argument("--window",action="store_true")
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.previous,a.fixture,a.manifest,a.window),sort_keys=True,allow_nan=False))
