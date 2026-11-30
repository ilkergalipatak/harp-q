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
from launch_k_wire import design,head_pairs,spin_pairs,window_qualified,layout_qualified,expand_qualified,keep_qualified,KEEP_RECEIPT


def read_increments(samples,count,pid=None):
    need(len(samples)==count and count>=2,"wrong number of process samples")
    pid=samples[0][0] if pid is None else pid
    prev=0;delta=[]
    for i,(p,v) in enumerate(samples):
        need(type(p) is int and p==pid and p>0 and type(v) is int and v>=prev,"invalid child I/O counter")
        if i>=2:delta.append(v-prev)
        prev=v
    return delta


def match_head(actual,ref,raw,*,host_check=None):
    need(raw["client_io"][0][0]==actual["pid"],"incorrect sampled child")
    match_head_state(actual,ref,raw,host_check=host_check)


def match_head_state(actual,ref,raw,*,host_check=None):
    from audit_k_host import check_head
    need(actual["scope"]==raw["cgroup"] and
         all(actual[k]==ref[k] for k in ("scores","prompt","slots","rows","storage","aux","cal","cert",
                                         "gpu","gib","seal","history","row","empty","stop")),"wrong head client")
    need("--fused-head" in raw["command"] and raw["command"][raw["command"].index("--arm")+1]=="host-q8x2",
         "wrong serving arm")
    for i,(s,b) in enumerate(zip(actual["steps"],ref["steps"],strict=True)):
        check_head(s,True,i)
        need(all(s[k]==b[k] for k in ("traffic","sources","kv","occupied","input","count","token","head")),
             "changed request or packet accounting")
        a,c=s["scope"],b["scope"]; ta,tc=a["transfer"],c["transfer"]
        need(all(a[k]==c[k] for k in ("kernel","dense","fused","limit","swap")) and
             all(ta[k]==tc[k] for k in ("host_mode","host_sha","uploads","slot_bytes")),"wrong operator")
        if host_check is None:
            need([v[:3] for v in ta["host"]]==[v[:3] for v in tc["host"]],"wrong activation")
        else:host_check(ta,tc,i)
        need(s["io"][1]-s["io"][0]>=sum(v[2] for v in s["traffic"]),"underreported guest I/O")


def audit(root,prior,manifest,primary,seal,head_fixture=None,window=False,layout=False,expand_sha=None,spin_parent=None,keep=False,native_auth=False,attest=None):
    old=bounded(prior/"audit.json",PRIMARY)
    first=bounded((spin_parent or root)/"audit.json",primary)
    if spin_parent:need(expand_sha and primary=="7ef618df41740016b70a3d25b5ed0a72d4c03eeed17aab1a49987819ee32ed6e","wrong policy baseline")
    heads=head_fixture is not None
    if attest:
        from launch_k_wire import ATTEST_PRIMARY,AUTH_SHORT,SEAL,attest_budgets
        from screen_k_attest import TABLE
        from audit_k_slab import check_attest_pages
        budgets=attest_budgets(first,expand_sha)
        need(heads and budgets and primary==ATTEST_PRIMARY and seal==SEAL and not (keep or spin_parent or window or layout or native_auth),
             "unqualified external attestation trial")
        external=bounded(attest/"wire-audit.json",AUTH_SHORT)
    elif native_auth:
        from launch_k_wire import auth_budgets
        budgets=auth_budgets(first,expand_sha)
        need(heads and budgets and first["fixture"]==seal and not (keep or spin_parent or window or layout),
             "unqualified first-read experiment")
    elif keep:
        need(heads and expand_sha and primary==KEEP_RECEIPT and not spin_parent and
             keep_qualified(first,expand_sha) and first["fixture"]==seal,"ineligible demand retention")
    elif expand_sha:
        need(heads and expand_qualified(first,expand_sha) and first["fixture"]==seal,"ineligible expansion")
    elif layout:
        need(heads and layout_qualified(first) and first["fixture"]==seal,"ineligible placement")
    elif window:
        need(heads and window_qualified(first) and first["fixture"]==seal,"ineligible window")
    else:
        eligible=(all(first["summary"][g]["head"]["parity"] and first["summary"][g]["combined"]["reference"]
                      for g in ("2","4")) if heads else first["summary"]["4"]["passed"])
        need(eligible and first["primary"]==PRIMARY,"ineligible transfer arm")
    meta=bounded((head_fixture or root)/"wire-weights/seal.json",seal)
    ids=npfile(prior/"panel/ids.npy",PANEL)
    records={};lines=[];scopes=set()
    for name,row,h,arm,g in (spin_pairs() if spin_parent else head_pairs() if heads else ((*t,4) for t in design())):
        if (native_auth or attest) and g not in budgets:continue
        if keep and g!=4:continue
        if window and g!=2:continue
        if layout and g!=4:continue
        lines.extend(["START "+name,"DONE "+name])
        base=root/"wire"/name;d=base/"stream";r=json.loads((d/"raw.json").read_bytes())
        if attest:
            previous=bounded(attest/"wire"/name/"stream/raw.json",external["records"][name]["raw"])["command"]
            if arm=="packet":
                cmd=r["command"]
                need(Path(cmd[8]).parts[-3:]==("wire",name,"packet") and cmd[:-3]==previous[:8]+[cmd[8]]+previous[9:]
                     and cmd[-3:]==["--attestation",str(Path(cmd[8]).parents[2]/"fixture.hqat"),TABLE],
                     "different packet client or attestation")
                check_attest_pages(r["cold_attestation"])
            else:
                need(r["command"]==previous and "cold_attestation" not in r,"changed llama.cpp control")
        verify_admission(GPU,r["idle"]);expected=encode_request(ids[row].tolist(),8,h)
        need((r["gpu"],r["mode"],r["row"],r["panel"],r["request"],r["rc"],r["limit"],r["swap"],
              r["swap_current"],r["filesystem_cold_verified"],r["client_vram_cap"])==
             (GPU,h,row,PANEL,expected,0,g<<30,0,0,True,None),"invalid trial envelope")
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
            verify_admission(GPU,actual["idle"])
            need(actual["scores"]==sha256_file(p/"scores.npy") and actual["prompt"]==ids[row,:16].tolist(),"wrong scores/prompt")
            if heads:
                tag=f"d{name[1]}-g{g}-r{row}-{h}-host-q8x2-head"
                need(("--window" in r["command"])==(window or bool(expand_sha and g==2))
                     and "--stall-trace" not in r["command"],"wrong window arm")
                if window:tag=f"w{name[1]}-g{g}-r{row}-{h}-window"
                need(("--attention-layout" in r["command"])==(layout or bool(expand_sha and g==4)),"wrong layout")
                if layout:tag=f"n{name[1]}-g{g}-r{row}-{h}-layout"
                if expand_sha:
                    tag=f"c{name[1]}-g{g}-r{row}-{h}-expand";cmd=r["command"]
                    need(cmd[cmd.index("--expand-sha")+1]==expand_sha and "--expand-lib" in cmd and
                         not {"--cold","--ffn","--pair-lib"}.intersection(cmd) and
                         ("--stage-budget" in cmd)==keep,"different first-read or expansion path")
                    if attest:
                        tag=f"a{name[1]}-g{g}-r{row}-{h}-attested"
                    elif native_auth:
                        need(cmd[-2:]==["--native-auth","parallel"],"wrong first-read verifier")
                        tag=f"c{name[1]}-g{g}-r{row}-{h}-parallel"
                    elif "--native-auth" in cmd:raise ValueError("unexpected first-read comparison")
                    if keep:
                        need(cmd[cmd.index("--stage-budget")+1]=="keep","wrong retention")
                        tag=f"t{name[1]}-g4-r{row}-{h}-keep"
                ref=bounded((spin_parent or root)/"out"/tag/"packet/run.json",first["cases"][tag]["run"])
                match_head(actual,ref,r)
                if attest:
                    need(actual["initial"]["attestation"]==ref["initial"]["attestation"] and all(
                        s["scope"]["attestation"]==b["scope"]["attestation"] for s,b in
                        zip(actual["steps"],ref["steps"],strict=True)),"different frame verification")
                if native_auth or attest:
                    need(all(s["scope"]["auth"]==b["scope"]["auth"] and s["memory"]==b["memory"]
                             for s,b in zip(actual["steps"],ref["steps"],strict=True)),"changed authentication or memory")
                if expand_sha:
                    need(all(s["scope"].get("expanded",[])==b["scope"].get("expanded",[]) for s,b in
                             zip(actual["steps"],ref["steps"],strict=True)),"changed native expansion schedule")
                if keep:
                    for s,b in zip(actual["steps"],ref["steps"],strict=True):
                        need(all(s["scope"]["transfer"][k]==b["scope"]["transfer"][k] for k in
                                 ("moved","fallback","old_capacity","reachable_capacity")) and
                             s["memory"]==b["memory"],"different retention or allocator ledger")
            else:
                ref_name=f"r{row}-{h}-4-ahead"
                ref=bounded(prior/"out"/ref_name/"run.json",old["cases"][ref_name]["raw"])
                need(actual["scope"]==r["cgroup"] and actual["scores"]==ref["scores"]
                     and actual["slots"]==ref["slots"],"wrong packet client")
                for i,(s,b) in enumerate(zip(actual["steps"],ref["steps"],strict=True)):
                    bill=validate_step(s,b,"fused",i==0,KERNEL)
                    names=[v[0] for v in b["traffic"] if v[3]] if i else []
                    need(s["scope"]["transfer"]["uploads"]==names and (i==0 or bill[2]==0),
                         "wrong transfer or extra warm reads")
        records[name]=dict(raw=sha256_file(d/"raw.json"),peak=r["peak"],within_peak=r["peak"]<=r["limit"],
                           max_events=events["max"],ttft_ms=clock["ttft_ns"]/1e6,
                           gaps_ms=[v/1e6 for v in clock["decode_ns"]])
        if heads:
            records[name]["read_bytes"]=read_increments(r["client_io"],len(r["events"]))
            records[name]["gib"]=g
        if spin_parent or keep or native_auth or attest:
            from harpq.k_spin import warm_cpu
            records[name]["cpu_ms"]=warm_cpu(r["spin"],"default" if keep or native_auth or attest else name.rsplit("-",1)[1],r["client_io"][0][0])
    need((root/"wire.log").read_text().splitlines()==lines,"incomplete series")
    summary={}
    if heads:
        from harpq.k_transfer import gains
        if spin_parent:
            def group(arm,policy):
                return [records[f"w{rep}-g4-r{row}-{h}-{arm}-{policy}"] for rep in (0,1) for row,h in ((1,"own"),(3,"common"))]
            def compare(a,b):
                clock=gains([v["gaps_ms"] for v in a],[v["gaps_ms"] for v in b])
                first=float(np.mean([v["ttft_ms"] for v in b])/np.mean([v["ttft_ms"] for v in a]))
                return dict(clock=clock,first_ratio=first,passed=clock["passed"] and first<=1.05 and
                            clock["new"]["p95"]<=1.05*clock["old"]["p95"] and all(v["within_peak"] for v in a+b))
            for arm in ("packet","q4"):
                summary[arm]=compare(group(arm,"default"),group(arm,"zero"))
                for mode in ("default","zero"):
                    rows=group(arm,mode)
                    summary[arm+":"+mode]=dict(first=float(np.mean([v["ttft_ms"] for v in rows])),
                        cpu_ms=float(np.mean([v["cpu_ms"] for v in rows])),read=float(np.mean([v["read_bytes"] for v in rows])))
            for mode in ("default","zero"):summary["external:"+mode]=compare(group("q4",mode),group("packet",mode))
            return dict(primary=primary,fixture=seal,control=WIRE,records=records,summary=summary,formal_gate=False)
        for g in (sorted(budgets) if native_auth or attest else (4,) if layout or keep else (2,) if window else (2,4)):
            by={arm:[records[k] for k,row,h,a,gg in head_pairs() if gg==g and a==arm] for arm in ("packet","q4")}
            clock=gains([v["gaps_ms"] for v in by["q4"]],[v["gaps_ms"] for v in by["packet"]])
            summary[g]=dict(clock=clock)
            for arm,rows in by.items():
                reads=[b for v in rows for b in v["read_bytes"]]
                summary[g][arm]=dict(first_ms=float(np.mean([v["ttft_ms"] for v in rows])),
                                     mean_read=float(np.mean(reads)),p50_read=float(np.median(reads)),sum_read=sum(reads),
                                     peak=max(v["peak"] for v in rows),over_peak=sum(not v["within_peak"] for v in rows))
            if keep or native_auth or attest:
                t=summary[g];c=t["clock"]
                t["passed"]=bool(c["passed"] and t["packet"]["first_ms"]<=1.05*t["q4"]["first_ms"] and
                                 c["new"]["p95"]<=1.05*c["old"]["p95"] and not(t["packet"]["over_peak"] or t["q4"]["over_peak"]))
        return dict(primary=primary,fixture=seal,control=WIRE,records=records,summary=summary,
                    certified_total_vram=False,publication_verdict=False)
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
    p.add_argument("--head-fixture",type=Path)
    group=p.add_mutually_exclusive_group();group.add_argument("--window",action="store_true")
    group.add_argument("--layout",action="store_true")
    group.add_argument("--expand-sha")
    sub=p.add_mutually_exclusive_group();sub.add_argument("--spin-parent",type=Path);sub.add_argument("--keep",action="store_true")
    sub.add_argument("--native-auth",action="store_true")
    sub.add_argument("--attest",type=Path,metavar="FROZEN_CONTROL_STUDY")
    a=p.parse_args();print(json.dumps(audit(a.root,a.prior,a.manifest,a.primary,a.fixture,a.head_fixture,a.window,a.layout,a.expand_sha,a.spin_parent,a.keep,a.native_auth,a.attest),sort_keys=True,allow_nan=False))
