"""Audit paid cache admission against the exact same thin-control requests."""
from pathlib import Path
import json
import numpy as np
from audit_thin_mistral import audit as baseline,board,read,H,GPU,verify_admission
try:
    from harpq.thin_step import verify_packed,host_limit
except ModuleNotFoundError as exc:
    if exc.name!="harpq.thin_step":raise
    from thin_step import verify_packed,host_limit


def audit(d,tight,constant,inputs,native):
    base=baseline(tight,constant,inputs,native,1536,record_verdict=True)
    assert base==read(tight/"report-with-verdict.json")
    assert not any(k.startswith("harp.") or k=="cert" for k in base["host_verdict"]["overshoot_bytes"])
    prev=base["harp"]
    assert prev["matches"]==54
    req=[];ms=[];scopes=set();pins={};peaks=[];hosts=[];n=0
    for b in range(2):
        p=d/f"{b}.packed.json";v=read(p);pins[p.name]=H(p)
        orig=read(tight/f"{b}.thin.json")
        assert v["scope"] not in scopes and v["scope"]!=orig["scope"]
        scopes.add(v["scope"])
        for k in ("gpu","inputs","block","limit","old","opened","envelope"):
            assert orig[k]==v[k]
        assert v["gpu"]==GPU and v["limit"]==2560<<20
        verify_admission(GPU,v["idle"]);host_limit("1536",v["envelope"])
        events=dict(l.split() for l in v["events"].splitlines())
        assert events["oom_kill"]==events["oom"]=="0" and 0<v["host"]<=1536<<20
        assert [v["startup"][k] for k in ("paid","calls")]==[182312960,67]
        peaks.append(v["peak"]);hosts.append(v["host"])
        for r,old in zip(v["rows"],orig["rows"],strict=True):
            assert (r["row"],r["warm"])==(old["row"],old["warm"]) and len(r["steps"])==9
            elapsed=[]
            for j,(s,o) in enumerate(zip(r["steps"],old["steps"],strict=True)):
                bill=s["common"][0]+s["gates"][0]
                if r["warm"]:assert s["guest"]>=bill
                verify_packed(s if not r["warm"] else dict(s,guest=bill),j,o["hashes"])
                assert s["reserved"]<=v["peak"]<=v["limit"]
                n+=1;elapsed.append(s["ns"]/1e6)
            if not r["warm"]:
                assert sum(s["guest"] for s in r["steps"])==26438270976
                req.append(sum(elapsed)/1000);ms+=elapsed[1:]
    bp=board(d/"board.csv");pins["board.csv"]=H(d/"board.csv")
    quant=np.quantile(ms,[.5,.95]).tolist()
    diff=100*(float(np.median(req))/prev["median_s"]-1)
    wins=sum(x<y for x,y in zip(req,prev["request_s"],strict=True))
    assert n==54 and len(req)==4 and len(ms)==32
    return dict(matches=n,requests=req,median_s=float(np.median(req)),ms=quant,delta_pct=diff,
                p95_pct=100*(quant[1]/prev["decode_ms"][1]-1),wins=wins,board=bp,
                passed=bool(bp<=2560 and diff < -5 and wins>=3 and quant[1]<=prev["decode_ms"][1]),
                host=max(hosts),peak=max(peaks),bytes=26438270976,baseline=H(tight/"report-with-verdict.json"),
                native_comparison_qualified=base["qualified_comparison"],receipts=pins)


if __name__=="__main__":
    import argparse
    if not __debug__:raise RuntimeError("evidence requires assertions")
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("study","tight","constant","inputs","native"):p.add_argument(n,type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.study,args.tight,args.constant,args.inputs,args.native),sort_keys=True,allow_nan=False))
