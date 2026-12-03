"""Compare four G27/G29 requests to the same independent numerical witness."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from audit_live_extents import BASE,check_calls,checked,compare,PROMPT_IDS
from harpq.literal_transport import geometry,INDEX,SIZES
from harpq.physical_gate_index import parse_index

TAGS=("1-lut","2-literal","3-literal","4-lut")
CODED="d7dfddcf424315deab74b6c5c93864b8e502cbb5066a2548ea21ff9653b3762d"
LIB="f3f931fbde368e40f748a5c541414f4f003e74e2aa03086d4159fa07d8f56a29"
G11_MARGINAL=229462016


def literal_trace(original):
    if not original or list(original[0])!=[-1,-1,0,INDEX]:
        raise ValueError("missing paid index")
    trace=[[-1,-1,0,INDEX]]
    for k,s,_,_ in original[1:]:
        if not 0<=k<448 or s not in (0,1,2) or (s==2 and k//14%2):
            raise ValueError("invalid stage for layer")
        size=SIZES[s]+4096
        ordinal=k if s<2 else k//28*14+k%14
        trace.append([k,s,ordinal*size,size])
    return trace


def priced_layout():
    # Build each stage's sequential byte positions independently of the writer.
    ends=[0,0,0]
    rows={}
    for k in range(448):
        odd=k//14%2
        for s in range(2 if odd else 3):
            n=1101824 if s==1 and odd else SIZES[s]+4096
            rows[k,s]=(ends[s],n)
            ends[s]+=n
    return rows


def check_priced_catalogs(literal,hybrid):
    layout=priced_layout()
    if not layout.keys()==literal.keys()==hybrid.keys():
        raise ValueError("not the complete split bank")
    shared=rebound=0
    for key,extent in layout.items():
        k,s=key
        different=(s==1 and k//14%2==1)
        if hybrid[key][:2]!=extent or (hybrid[key][2]!=literal[key][2])!=different:
            raise ValueError("wrong priced interval or frame identity")
        if different: rebound+=1
        else: shared+=1
    return shared,rebound


def hybrid_trace(original):
    rows=priced_layout()
    if not original or list(original[0])!=[-1,-1,0,INDEX]:
        raise ValueError("missing paid index")
    trace=[list(original[0])]
    for k,s,_,old_n in original[1:]:
        if (k,s) not in rows: raise ValueError("invalid stage for layer")
        off,n=rows[k,s]
        if (s==2 or (s==1 and k//14%2)) and n!=old_n:
            raise ValueError("optional frame price changed")
        trace.append([k,s,off,n])
    return trace


def verdict(times,raw_warm,lut_warm,raw_disk,lut_disk):
    if len(times)!=4 or min(*times,raw_warm,lut_warm,raw_disk,lut_disk)<=0:
        raise ValueError("missing paired measurements")
    pairs=((times[0],times[1]),(times[3],times[2]))
    return {"pass": all(100*b<=80*a for a,b in pairs) and
            100*raw_warm<=106*lut_warm and 100*raw_disk<=108*lut_disk,
            "gain_percent":[100*(a-b)/a for a,b in pairs],
            "warm_extra_percent":100*(raw_warm-lut_warm)/lut_warm,
            "bank_extra_percent":100*(raw_disk-lut_disk)/lut_disk}


def check_process(scope,scopes,steps):
    if not isinstance(scope,str) or not scope.endswith(".scope") or scope in scopes:
        raise ValueError("missing or reused process scope")
    for step in steps:
        io,forward,verified=(step[k] for k in ("io_ns","forward_ns","verified_step_ns"))
        if any(type(t) is not int for t in (io,forward,verified)) or not 0<io<=forward<=verified:
            raise ValueError("inconsistent physical-read, forward or witness timer")
    scopes.add(scope)


def check_gate_bill(trace,reported):
    """Reprice an already address-verified split trace, independently of its producer."""
    index=trace[0][3]
    mandatory=marginal=0
    counts=[0,0,0]
    for k,stage,_,size in trace[1:]:
        counts[stage]+=1
        # Even layers require a middle frame before buying a tail. For odd layers
        # the middle frame is itself the optional purchase.
        if stage==2 or (stage==1 and (k//14)%2):
            marginal+=size
        else:
            mandatory+=size
    bill=dict(index=index,mandatory=mandatory,marginal=marginal,
              total=index+mandatory+marginal,stage_reads=counts)
    if bill!=reported:
        raise ValueError("incorrect compulsory or optional wire fee")
    return marginal


def audit(root,prior,builder_pin,*,budget_only=False):
    ref=checked(prior/"split.json",BASE)
    ot=checked(prior/"split-trace.json",ref["trace"])
    build=checked(root/"builder.json",builder_pin)
    variant="hybrid" if "hybrid" in build else "literal"
    hybrid=variant=="hybrid"
    if hybrid and (build["source"]!="621039758746fc714b9b857ccae9c81446d93fbcb0aa5f20538dc858161f0640"
            or (build["all_odd_middles"],build["all_even_tails"])!=(224,224)):
        raise ValueError("unqualified hybrid source or census")
    physical=root/"bank"/"variant"/variant
    meta=checked(physical/"banks.json",build[variant])["split"]
    index=(physical/"split"/"index.bin").read_bytes()
    bank_bytes,gate_bytes=(1894719488,1656254464) if hybrid else geometry()
    if (build["old"]!=CODED or sha256(index).hexdigest()!=meta["index"] or
        build["bank_bytes"]!=meta["total"] or meta["total"]!=bank_bytes or
        meta["allocated"]!=build["allocated"] or not meta["total"]<=meta["allocated"]<=2<<30):
        raise ValueError("wrong disk bank or allocation")
    sizes={s:meta["files"][f"{s}.pack"][0] for s in range(3)}
    ix=parse_index(index,sizes)
    if hybrid:
        ancestor=(root/"source-literal-index.bin").read_bytes()
        if sha256(ancestor).hexdigest()!="18be9d2e6d82e3345496d2c306d4a10faf371e0f69d916d412f58b05a39881ee":
            raise ValueError("not the admitted G27 literal index")
        old_ix=parse_index(ancestor,{s:n for s,n in enumerate((1176240128,500957184,221118464))})
        check_priced_catalogs(old_ix,ix)
    if sum(sizes.values())+len(index)!=build["bank_bytes"] or len(ix)!=1120:
        raise ValueError("incomplete or uncharged index")
    runs={}
    warms={}
    times=[]
    scopes=set()
    fees={}
    for tag in (s.replace("literal",variant) for s in TAGS):
        d=root/tag
        pins={f:h for h,f in (line.split() for line in (d/"receipt.sha256").read_text().splitlines())}
        c=checked(d/"codec.json",pins["codec.json"])
        r=checked(d/"split.json",pins["split.json"])
        tr=checked(d/"split-trace.json",pins["split-trace.json"])
        check_process(r["scope"],scopes,r["steps"])
        mode=tag.split("-")[1]
        fees[tag]=[]
        if (c["mode"]!=mode or c["lib"]!=LIB or c["builder"]!=builder_pin or
                c["bank"]!=(CODED if mode=="lut" else build[variant]) or
                c["calls"]!={"lut":90160,"hybrid":14896,"literal":0}[mode] or c["result"]!=pins["split.json"] or
                r["trace"]!=pins["split-trace.json"] or r["io_mode"]!="single" or
                r["arm"]!="split" or r["quality_scored"] or
                any(r[k]!=ref[k] for k in ("gpu","cuda","torch","fit","prompt","startup","generated","sources")) or
                not 0<r["gpu_reserved"]<=4<<30 or not 0<r["host_peak"]<=4<<30 or
                compare(ref["steps"],r["steps"],PROMPT_IDS,4)!=r["generated"]):
            raise ValueError("incorrect decoder, source, scope or numerical outcome")
        for step,old,trace,oldtrace in zip(r["steps"],ref["steps"],tr,ot,strict=True):
            expected=oldtrace if mode=="lut" else (hybrid_trace if hybrid else literal_trace)(oldtrace)
            if trace!=expected or len(trace)!=890:
                raise ValueError("unpaid or wrong physical frame")
            if mode!="lut" and any(ix[k,s][:2]!=(off,n) for k,s,off,n in trace[1:]):
                raise ValueError("transport addresses do not agree with the sealed index")
            check_calls(trace,step["direct_calls"],"single")
            fees[tag].append(check_gate_bill(trace,step["gates"]))
            if hybrid and fees[tag][-1]!=G11_MARGINAL:
                raise ValueError("not an exact-budget comparison")
            bill=step["gates"]["total"]
            if (any(step[k]!=old[k] for k in ("common","common_cache","gate_h2d")) or
                    bill!=(old["gates"]["total"] if mode=="lut" else gate_bytes) or
                    sum(row[3] for row in trace)!=bill or step["guest"]<bill+step["common"]):
                raise ValueError("incorrect paid bytes or residency")
        decode=r["steps"][4:7]
        if len(decode)!=3 or len(r["steps"])!=7:
            raise ValueError("wrong decode interval")
        warm={s["gates"]["total"]+s["common"] for s in decode}
        if len(warm)!=1 or (mode in warms and warms[mode] not in warm):
            raise ValueError("inconsistent warm fee")
        warms[mode]=warm.pop()
        ns=[s["forward_ns"] for s in decode]
        times.append(median(ns))
        runs[tag]=dict(pin=pins["split.json"],codec=pins["codec.json"],calls=c["calls"],
                       decode_s=[v/1e9 for v in ns],median_s=times[-1]/1e9,warm=warms[mode],
                       gpu=r["gpu_reserved"],host=r["host_peak"])
    if budget_only:
        return dict(g11_marginal_bytes=G11_MARGINAL,quality_scored=False,
                    runs={tag:dict(marginal_bytes=ns,exact_budget=all(n==G11_MARGINAL for n in ns))
                          for tag,ns in fees.items()})
    return dict(runs=runs,builder=builder_pin,decision=verdict(times,warms[variant],warms["lut"],
                build["bank_bytes"],1780891648),quality_scored=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("prior",type=Path)
    parser.add_argument("builder_pin")
    parser.add_argument("--budget",action="store_true",help="report exact G11 optional file bytes per step")
    args=parser.parse_args()
    print(json.dumps(audit(args.root,args.prior,args.builder_pin,budget_only=args.budget),sort_keys=True))
