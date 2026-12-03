"""Independent gates: inherited model/cap proof, exact address/H2D proof, paired clocks."""
from bisect import bisect_right
import json
import os
from pathlib import Path
import sys
import numpy as np
from harpq.integrity import sha256_file as H
from audit_ram_exchange import checked_cell,load
from exchange_addresses import compare_reads,device_totals,guarded_window
from lane_replication import compare
from stream_spans import _union,without_device

MODES=("inc","serial","ahead")
SIZE=3735552
PRIOR="c93a850be75eea4c45f72ca95b3e1a70c9528181ebcf2f267491b9ddc97a8b25"


def cell(p,mode,b):
    assert mode in MODES
    v=checked_cell(p,Path(os.environ["FR"]),b)
    w=load(p/"worker.json")
    for row in w["rows"]:
        for s in row["steps"]:
            if mode=="inc":assert "pipeline" not in s
            else:assert s["pipeline"]==[mode,SIZE*2,448,416 if mode=="ahead" else 0]
    assert all(bill==[23234347008,5888] for bill in v["bills"].values())
    return v


def jsonl(p):
    with p.open() as f:return [json.loads(line) for line in f]


def witness():
    prg=Path(os.environ["PRG"])
    assert H(prg/"report.json")==PRIOR
    pins=load(prg/"report.json")["pins"]["0"]
    prior=prg/"x.0.0/addresses.jsonl";assert H(prior)==pins["addresses"]
    old=jsonl(prior);assert len(old)==18;out={};scopes=set()
    for mode in MODES[1:]:
        p=Path("w."+mode);q=cell(p,mode,0);assert q["scope"] not in scopes;scopes.add(q["scope"])
        w=load(p/"worker.json")
        data=jsonl(p/"addresses.jsonl");traces=jsonl(p/"temporal.jsonl")
        assert len(traces)==27 and len(data)==18
        windows=[guarded_window(x[5],10000000) for x in data]
        gpu=[[] for _ in data];starts=[a for a,b in windows]
        with (p/"gpu.tsv").open() as f:copies=device_totals(windows,f)
        with (p/"gpu.tsv").open() as f:
            for line in f:
                a,z,*_=line.split("\t");a=int(a);z=int(z);i=bisect_right(starts,a)-1
                if i>=0 and a<windows[i][1]:gpu[i].append((a,z))
        stats=[]
        for i,(v,ref,copied,trace) in enumerate(zip(data,old,copies,traces[9:],strict=True)):
            row,j,a,z,reads,guards=v
            assert (row,j)==(40+i//9,i%9) and ref[:2]==[row,j] and guards[2:4]==[a,z]
            compare_reads(ref[4],reads,[],[])
            step=w["rows"][1+i//9]["steps"][j]
            assert z-a==step["ns"] and sum(n for _,_,n in reads)==step["guest"]
            assert copied==step["gates"][0]+step["projection_h2d"][0]
            assert all(a<=s<e<=z for _,_,_,s,e in trace)
            rs=[(r,k,s,e) for tag,r,k,s,e in trace if tag=="read"]
            checks={(r,k):(s,e) for tag,r,k,s,e in trace if tag=="verify"}
            assert [(r,k) for r,k,_,_ in rs]==[(8*m,m%2) for m in range(448)]
            assert len(checks)==sum(tag=="verify" for tag,*_ in trace)==(896 if j in (4,5,6) else 1120)
            for m,(r,k,s,e) in enumerate(rs):
                assert e<=checks[r,0][0] and checks[r,0][1]<=checks[r,1][0]
                if m>=2:assert checks[r-16,1][1]<=s  # never reuse a live slot
                if m and m%14==0:assert checks[r-8,1][1]<=s  # no layer lookahead
            read=[(s,e) for _,_,s,e in rs];auth=list(checks.values())
            total=_union(read)
            stats.append([total,total-without_device(read,auth),total-without_device(read,gpu[i])])
        assert sum(copies)==52876541952
        decode=[s for i,s in enumerate(stats) if i%9]
        if mode=="serial":assert all(s[1]==0 for s in stats)
        if mode=="ahead":assert sum(s[1] for s in decode)>0
        out[mode]=dict(scope=q["scope"],board=q["board"],host=q["host"]["peak"],h2d=sum(copies),
            decode_read_verify_gpu_ms=(np.mean(decode,axis=0)/1e6).tolist(),
            pins=dict(q["pins"],addresses=H(p/"addresses.jsonl"),temporal=H(p/"temporal.jsonl"),gpu=H(p/"gpu.tsv")))
    return dict(prior=PRIOR,matched_forwards_per_arm=18,arms=out)


def clock():
    cells={};rows={m:{} for m in MODES};scopes=set();metrics={}
    for m in MODES:
        group=[]
        for b in range(4):
            p=Path(f"{m}.{b}");v=cell(p,m,b)
            assert v["scope"] not in scopes;scopes.add(v["scope"]);group.append(v)
            cells[str(p)]=v;rows[m].update(v["data"])
        vec=list(rows[m].values());steps=[x for _,d in vec for x in d]
        metrics[m]=dict(request_s=float(np.median([s for s,_ in vec])),
                        decode_ms=np.quantile(steps,[.5,.95]).tolist(),mean_ms=float(np.mean(steps)),
                        board=max(q["board"] for q in group),host=max(q["host"]["peak"] for q in group))
    return dict(witness=H(Path("witness.json")),cells=cells,metrics=metrics,
                comparisons={m:compare(rows["ahead"],rows[m],True) for m in ("inc","serial")})


if __name__=="__main__":
    if not __debug__:raise RuntimeError("research checks require assertions")
    op,*args=sys.argv[1:]
    if op=="cell":v=cell(Path(args[0]),args[1],int(args[2]))
    elif op=="witness":v=witness()
    elif op=="clock":v=clock()
    else:raise ValueError("unknown evidence mode")
    print(json.dumps(v,sort_keys=True,allow_nan=False))
