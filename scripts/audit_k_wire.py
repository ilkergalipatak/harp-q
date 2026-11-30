"""Same observer, actual greedy histories, private guest-cache-cold files; not a total-VRAM comparison."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_k_fused import validate_step
from audit_k_tail import bounded,npfile,need,sha256_file,GPU,verify_admission
from audit_original_k_requests import PRIMARY
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request,score_events
from harpq.k_requests import PANEL,KERNEL,WIRE
from k_wire_weights import packet_inventory,q4_inventory
from launch_k_wire import design


def audit(root,prior,manifest,primary,seal):
    old=bounded(prior/"audit.json",PRIMARY)
    first=bounded(root/"audit.json",primary)
    need(first["summary"]["4"]["passed"] and first["primary"]==PRIMARY,"ineligible transfer arm")
    meta=bounded(root/"wire-weights/seal.json",seal)
    ids=npfile(prior/"panel/ids.npy",PANEL)
    records={};lines=[];scopes=set()
    for name,row,h,arm in design():
        lines.extend(["START "+name,"DONE "+name])
        base=root/"wire"/name;d=base/"stream";r=json.loads((d/"raw.json").read_bytes())
        verify_admission(GPU,r["idle"]);expected=encode_request(ids[row].tolist(),8,h)
        need((r["gpu"],r["mode"],r["row"],r["panel"],r["request"],r["rc"],r["limit"],r["swap"],
              r["swap_current"],r["filesystem_cold_verified"],r["client_vram_cap"])==
             (GPU,h,row,PANEL,expected,0,4<<30,0,0,True,None),"invalid trial envelope")
        need(r["cgroup"].startswith("run-") and r["cgroup"] not in scopes and r["peak"]>0,"reused group")
        scopes.add(r["cgroup"])
        events={k:int(v) for k,v in (s.split() for s in r["memory_events"].splitlines())}
        need(not events["oom"] and not events["oom_kill"],"OOM")
        check_cold_pages(packet_inventory(manifest) if arm=="packet" else q4_inventory(),meta[arm],r["cold"])
        need((r["cold"]["arm"],r["cold"]["seal"])==(arm,seal) and sha256_file(d/"stderr")==r["stderr"],"bad cold evidence")
        clock=score_events(r["launch"],r["events"],expected,h)
        need(clock==json.loads((d/"scores.json").read_bytes()) and
             clock["tokens"]==old["requests"][f"r{row}-{h}"]["candidate" if arm=="packet" else "control"]
             and clock["stop"]=="horizon" and len(clock["decode_ns"])==7,"changed history, output or clock")
        if arm=="q4":
            need(r["command"][-4:]==["14","16","0","--wire-"+h] and
                 "offloaded 14/33 layers to GPU" in (d/"stderr").read_text(),"different offload")
        else:
            p=base/"packet";actual=json.loads((p/"run.json").read_bytes())
            ref_name=f"r{row}-{h}-4-ahead"
            ref=bounded(prior/"out"/ref_name/"run.json",old["cases"][ref_name]["raw"])
            verify_admission(GPU,actual["idle"])
            need(actual["scope"]==r["cgroup"] and actual["scores"]==sha256_file(p/"scores.npy")==ref["scores"]
                 and actual["prompt"]==ids[row,:16].tolist() and actual["slots"]==ref["slots"],"wrong packet client")
            for i,(s,b) in enumerate(zip(actual["steps"],ref["steps"],strict=True)):
                bill=validate_step(s,b,"fused",i==0,KERNEL)
                names=[v[0] for v in b["traffic"] if v[3]] if i else []
                need(s["scope"]["transfer"]["uploads"]==names and (i==0 or bill[2]==0),
                     "wrong transfer or extra warm reads")
        records[name]=dict(raw=sha256_file(d/"raw.json"),peak=r["peak"],within_peak=r["peak"]<=r["limit"],
                           max_events=events["max"],ttft_ms=clock["ttft_ns"]/1e6,
                           gaps_ms=[v/1e6 for v in clock["decode_ns"]])
    need((root/"wire.log").read_text().splitlines()==lines,"incomplete series")
    summary={}
    for arm in ("packet","q4"):
        group=[r for k,r in records.items() if k.endswith("-"+arm)]
        t=[x for r in group for x in r["gaps_ms"]]
        summary[arm]=dict(mean=float(np.mean(t)),p50=float(np.median(t)),p95=float(np.quantile(t,.95)),
                          first_ms=float(np.mean([r["ttft_ms"] for r in group])),peak=max(r["peak"] for r in group),
                          max_events=sum(r["max_events"] for r in group),over_peak=sum(not r["within_peak"] for r in group))
    ratios=[float(np.mean(records[k]["gaps_ms"])/np.mean(records[k.replace("packet","q4")]["gaps_ms"]))
            for k in records if k.endswith("packet")]
    return dict(primary=primary,fixture=seal,records=records,summary=summary,ratios=ratios,
                control=WIRE,certified_total_vram=False,publication_verdict=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","prior","manifest"):p.add_argument(n,type=Path)
    p.add_argument("primary");p.add_argument("fixture")
    a=p.parse_args();print(json.dumps(audit(a.root,a.prior,a.manifest,a.primary,a.fixture),sort_keys=True,allow_nan=False))
