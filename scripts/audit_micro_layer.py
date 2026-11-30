"""Independently audit the single-pass prefill and unchanged live decode. No race."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_micro_wire import PERIODS,archive,compare_outputs,check_policy,read,require,verify_admission,GPU
from audit_qcompact import MANIFEST,PKG
from harpq.anchor_residency import sizes
from harpq.anchor_wire import score_events
from harpq.lazy_experts import bound_bytes
from harpq.micro_prefill import position_queue,verified_base
from harpq.mistral_spec import PROJECTIONS
from harpq.qlang import depth
from harpq.qscan import check_queue
from harpq.qsmall import verify_scope

OLD="a9731eaae804177a03b005df309d75be5335cbe933089c9748a7050c58704302"
BILL="d3c99242a515823bcb882beb73cea31eca5f911c4f23587067d0f80a874b051a"

def audit(root,old,anchor,swap,ledger):
    def parse(s):
        pairs=[row.split() for row in s.splitlines()]
        table={p:h for h,p in pairs};require(len(pairs)==len(table));return table
    gold=parse(bound_bytes(old/"receipts.sha256",OLD,8192).decode())
    target=read(old/"prefill.json",BILL)
    pins=parse(ledger.read_text());used=set();seen=set();prev=0;periods={};cross={};first={}
    def receipt(d,tag,k,table):
        name=f"{tag}/{k}.json"
        if table is pins:used.add(name)
        return read(d/name,table[name])
    idx=read(anchor/"packs/manifest.json",MANIFEST)["matrices"].copy()
    idx.update(read(swap/"grouped/result.json",PKG)["matrices"])
    desired=[]
    for i in range(32):
        for op in PROJECTIONS:
            n=f"model.layers.{i}.{op}"
            level=2 if op=="mlp.up_proj" else 4 if op=="mlp.down_proj" and i in (1,24,29,30) else depth(n,"full")
            desired.append([n,level,*sizes(idx[n],level)])
    for tag in PERIODS[2:]:
        g=int(tag[1]);key=tag.rsplit("-",1)[1];od="g4-oracle-"+key
        a,b,r,w=[receipt(root,tag,k,pins) for k in ("scope-start","scope-end","result","stream")]
        require(verify_scope(a,b,g,prev,seen)=="finished" and b["peak"]<=g<<30)
        seen.add(b["scope"]);prev=b["end"]
        oldworker=receipt(old,tag,"result",gold);oracle=receipt(old,od,"result",gold)
        stream=receipt(old,tag,"stream",gold);req=stream["request"]
        require(w["rc"]==0 and w["request"]==req and a["begin"]<=w["launch"]<w["events"][-1][1]<=b["end"])
        s=score_events(w["launch"],w["events"],req,"own");require(s==w["scores"])
        check_policy(r);verify_admission(GPU,r["idle"])
        require(all(r[k]==oldworker[k] for k in ("gpu","manifest","package","probe","map","mode","budget","rep",
            "kernel","index","shared_gpu","pool","static_gpu","placement","host_cap","swap_cap","host_study","threads",
            "host_kernel","leaf_queue_kernel","up_band_pages","gpu_allocator_cap")))
        require(r["host_admission"]==dict(gib=g,scope=b["scope"],total_gpu_cap_verified=False)
                and 0<r["host_peak"]<=b["peak"] and 0<r["gpu_allocated_peak"]<=r["peak_reserved"]<=r["gpu_allocator_cap"]
                and r["memory_events"]["oom"]==r["memory_events"]["oom_kill"]==0 and set(r["panels"])=={"own"})
        p=r["panels"]["own"];f=p["prefill"];tokens=s["tokens"];n=15+len(tokens)
        x,c=archive(root/tag/"own.npz",p["archive"],n)
        ids=list(map(int,req.split()))[1:]+tokens[:-1];require(len(ids)==n)
        require(f["inputs"]==ids[:16] and f["predictions"]==x[:16].argmax(1).tolist()
                and x[15:].argmax(1).tolist()==tokens and type(f["guest_read_bytes"]) is int and f["guest_read_bytes"]>=0)
        mandatory=verified_base(f["base_history"],f["sources"],desired)
        require(f["embedding"]==[16*8192]*2 and len(f["pages"])==16)
        for j in range(16):require(check_queue(c[j],position_queue(f["leaf_queue"],32,16,j))==f["pages"][j])
        total=[mandatory[i]+f["embedding"][i]+sum(row[i] for row in f["pages"]) for i in (0,1)]
        require(total==target[tag]["once_per_layer_file_h2d"]==[5902041088,5788270592])
        control=oldworker["panels"]["own"];require(len(p["steps"])==n-16)
        for j,step in enumerate(p["steps"],16):
            ref=control["steps"][1]
            require(step["input"]==ids[j] and step["next"]==int(x[j].argmax())
                    and all(step[k]==ref[k] for k in ("base","embedding","sources"))
                    and step["pages"]==check_queue(c[j],step["leaf_queue"]) and step["pages"][:2]==ref["pages"][:2])
        oldids=oracle["inputs"];common=next((j for j,(v,t) in enumerate(zip(ids,oldids)) if v!=t),min(len(oldids),n))
        def proof(tag,pin):
            y,z=archive(old/tag/"own.npz",pin,len(oldids))
            return compare_outputs(x[:common],c[:common],(y[:common],z[:common]))
        out=periods[tag]=dict(serial=proof(tag,control["archive"]),dense=proof(od,oracle["archive"]),
            tokens=tokens,same_tokens=tokens==oracle["emitted"]==stream["scores"]["tokens"],positions=n,common=common,
            prefill_file_h2d=total,serial_file_h2d=target[tag]["serial_file_h2d"],guest_read_bytes=f["guest_read_bytes"],
            ttft_ns=s["ttft_ns"],serial_ttft_ns=stream["scores"]["ttft_ns"],decode_ns=s["decode_ns"],
            host_peak=b["peak"],torch_reserved=r["peak_reserved"],max_events=b["events"]["max"])
        if key not in first:first[key]=(x,c)
        else:cross[key]=bool(np.array_equal(first[key][0].view("u4"),x.view("u4")) and np.array_equal(first[key][1],c))
    require(used==set(pins) and set(cross)=={"wiki","play"})
    return dict(periods=periods,cross_exact=cross,passed=all(cross.values()) and all(
        s["same_tokens"] and s["common"]==s["positions"] and s["serial"]["passed"] and s["dense"]["passed"]
        for s in periods.values()),external_clock=False)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("study","serial","anchor","swap","ledger"):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(audit(a.study,a.serial,a.anchor,a.swap,a.ledger),sort_keys=True,allow_nan=False))
