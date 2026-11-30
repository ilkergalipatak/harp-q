"""Score the sixteen new processes against both previously qualified implementations."""
from argparse import ArgumentParser
import json
from pathlib import Path
from audit_micro_layer import OLD
from audit_micro_wire import GPU,archive,read,require,verify_admission
from harpq.anchor_wire import score_events
from harpq.lazy_experts import bound_bytes
from harpq.micro_prefill import clock_jobs,position_queue,ttft_screen
from harpq.qscan import check_queue
from harpq.qsmall import verify_scope

LAYER="5e64832d77fe57d1db5fc895bf9949746cac6ec246771d8ea52c25981998297d"

def audit(study,serial,layer,ledger):
    def pins(s):
        rows=[v.split() for v in s.splitlines()]
        table={n:h for h,n in rows};require(len(rows)==len(table));return table
    refs={arm:(d,pins(bound_bytes(d/"receipts.sha256",pin,8192).decode())) for arm,d,pin in
          (("layer",layer,LAYER),("serial",serial,OLD))}
    new=pins(ledger.read_text());used=set();seen=set();prev=0;periods={};cells={}
    for rep,g,arm,key in clock_jobs():
        tag=f"g{g}-r{rep}-{arm}-{key}";old=f"g{g}-physical-{key}";refdir,rpins=refs[arm]
        def original(k):return read(refdir/old/(k+".json"),rpins[f"{old}/{k}.json"])
        def receipt(k):
            name=f"{tag}/{k}.json";used.add(name);return read(study/name,new[name])
        a,b=receipt("scope-start"),receipt("scope-end")
        status=verify_scope(a,b,g,prev,seen);prev=b["end"];seen.add(b["scope"])
        outcome=periods[tag]=dict(status=status,peak=b["peak"],max_events=b["events"]["max"],cap=b["cap"])
        if status!="finished":
            for k in ("result","stream"):
                if f"{tag}/{k}.json" in new:receipt(k)
            continue
        r,w=receipt("result"),receipt("stream");o=original("result");gold=original("stream");req=gold["request"]
        verify_admission(GPU,r["idle"])
        require(r["rep"]==rep and all(r[k]==o[k] for k in ("gpu","manifest","package","probe","map","mode","budget",
            "kernel","index","shared_gpu","pool","static_gpu","placement","host_cap","swap_cap","host_study","threads",
            "host_kernel","leaf_queue_kernel","up_band_pages","gpu_allocator_cap")) and r["host_admission"]==dict(
            gib=g,scope=b["scope"],total_gpu_cap_verified=False) and r["memory_events"]["oom"]==r["memory_events"]["oom_kill"]==0
            and 0<r["host_peak"]<=b["peak"] and 0<r["gpu_allocated_peak"]<=r["peak_reserved"]<=r["gpu_allocator_cap"])
        require(w["rc"]==0 and w["request"]==req and a["begin"]<=w["launch"]<w["events"][-1][1]<=b["end"])
        s=score_events(w["launch"],w["events"],req,"own")
        require(s==w["scores"] and s["tokens"]==gold["scores"]["tokens"] and s["stop"]==gold["scores"]["stop"])
        p=r["panels"]["own"];other=o["panels"]["own"];n=15+len(s["tokens"])
        # Verify the hash against the actual new archive, not just two equal manifest strings.
        require(p["archive"]==other["archive"]);x,c=archive(study/tag/"own.npz",p["archive"],n)
        require(x[15:].argmax(1).tolist()==s["tokens"])
        start=0;file_bytes=h2d=0
        if arm=="layer":
            f=p["prefill"];ref=other["prefill"]
            require(all(f[k]==ref[k] for k in ("inputs","predictions","base_history","sources","pages","embedding")))
            for j in range(16):require(check_queue(c[j],position_queue(f["leaf_queue"],32,16,j))==f["pages"][j])
            file_bytes,h2d=[sum(row[i+2] for row in f["base_history"])+sum(row[i] for row in f["pages"])+
                            f["embedding"][i] for i in (0,1)]
            start=16
        else:require("prefill" not in p)
        require(len(p["steps"])==n-start)
        for j,(v,ref) in enumerate(zip(p["steps"],other["steps"],strict=True),start):
            require(all(v[k]==ref[k] for k in ("input","next","base","sources","pages","embedding"))
                    and check_queue(c[j],v["leaf_queue"])==v["pages"])
            if j<16:
                file_bytes+=sum(v[k][0] for k in ("base","pages","embedding"))
                h2d+=sum(v[k][1] for k in ("base","pages","embedding"))
        require([file_bytes,h2d]==([5902041088,5788270592] if arm=="layer" else
                [{2:57102696448,4:30430855168}[g],61915922432]))
        outcome.update(ttft_ns=s["ttft_ns"],ready_to_first_ns=w["events"][1][1]-w["events"][0][1],
                       decode_ns=s["decode_ns"],prefill_file_h2d=[file_bytes,h2d],torch_reserved=r["peak_reserved"])
        cells.setdefault((g,key,rep),{})[arm]=s["ttft_ns"]
    require(used==set(new))
    complete=all(v["status"]=="finished" and v["peak"]<=v["cap"] for v in periods.values())
    pairs={k:(v["serial"],v["layer"]) for k,v in cells.items() if set(v)=={"serial","layer"}}
    return dict(periods=periods,admitted=complete,ttft_pass=complete and ttft_screen(pairs),
                serial_then_layer_ns={f"g{g}-{k}-r{rep}":v for (g,k,rep),v in sorted(pairs.items())},
                external_clock=False,total_gpu_cap_verified=False)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("study","serial","layer","ledger"):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(audit(a.study,a.serial,a.layer,a.ledger),sort_keys=True,allow_nan=False))
