"""Rebuild the unprofiled three-way comparison from scoped workers and prior score bytes."""
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file as H
from harpq.mixtral_wsl import verify_admission
try:
    from harpq.host_extents import validate_host_step
    from harpq.reclaim_trial import scope_result
except ModuleNotFoundError as exc:
    if exc.name not in ("harpq.host_extents","harpq.reclaim_trial"):raise
    from host_extents import validate_host_step
    from reclaim_trial import scope_result

PARENT="84e1643fd48e879726293ef41eff4eb6a201d272e920af475137fee6c1f4313a"
GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
def read(p):return json.loads(p.read_bytes())


def audit(study,rc):
    assert H(rc/"report.json")==PARENT
    prior=read(rc/"report.json")["pins"];scopes=set();arms=[];pins={};limits=[]
    for workers in (0,1,2):
        requests=[];decode=[];boards=[];memory=[];reserved=[];matches=0
        for b in (0,1):
            cell=study/f"a.{workers}.{b}";p=cell/"worker.json";v=read(p)
            old=f"host/h.{b}/{b}.host.json";assert H(rc/old)==prior[old]
            o=read(rc/old);assert v["workers"]==workers and v["block"]==b
            for k in ("gpu","old","inputs","opened","limit","envelope","startup"):assert v[k]==o[k]
            assert v["gpu"]==GPU and v["envelope"]==[1536<<20,0]
            verify_admission(GPU,v["idle"])
            s=read(cell/"scope.json");assert s["status"]==0 and s["after"]["scope"]==v["scope"] not in scopes
            scopes.add(v["scope"]);lim=scope_result(s["before"],s["after"]);limits.append(lim);memory.append(lim["peak"])
            board=[l.split(", ") for l in (cell/"board.csv").read_text().splitlines()]
            assert board and all(u==GPU and m.isdecimal() for u,m in board)
            boards.append(max(int(m) for _,m in board));reserved.append(v["peak"])
            assert 0<v["host"]<=lim["peak"] and 0<v["peak"]<=v["limit"]==2560<<20
            for name in ("worker.json","scores.f32","scope.json","board.csv"):
                pins[f"{cell.name}/{name}"]=H(cell/name)
            assert pins[f"{cell.name}/scores.f32"]==prior[f"host/h.{b}/scores.f32"]
            for i,(r,oldrow) in enumerate(zip(v["rows"],o["rows"],strict=True)):
                assert (r["row"],r["warm"])==(oldrow["row"],oldrow["warm"])==((4,2*b,2*b+1)[i],not i)
                times=[];total=0
                for j,(step,ref) in enumerate(zip(r["steps"],oldrow["steps"],strict=True)):
                    bill=step["common"][0]+step["gates"][0]
                    if not i:assert step["guest"]>=bill
                    validate_host_step(step if i else dict(step,guest=bill),j,ref["hashes"])
                    total+=step["guest"];times.append(step["ns"]/1e6);matches+=1
                if i:
                    assert total==23234347008
                    requests.append(sum(times)/1000);decode+=times[1:]
        assert matches==54 and len(requests)==4 and len(decode)==32
        arms.append(dict(workers=workers,requests=requests,median_s=float(np.median(requests)),
                         decode_ms=np.quantile(decode,[.5,.95]).tolist(),mean_ms=float(np.mean(decode)),
                         matched=matches,board=max(boards),host=max(memory),reserved=max(reserved)))
    within=all(v["board"]<=2560 for v in arms) and not any(s["over"] for s in limits)
    comparisons={}
    for cand,ref in ((1,0),(2,0),(2,1)):
        a,z=arms[cand],arms[ref];wins=sum(x<y for x,y in zip(a["requests"],z["requests"],strict=True))
        d=100*(a["median_s"]/z["median_s"]-1);p=100*(a["decode_ms"][1]/z["decode_ms"][1]-1)
        comparisons[f"{cand}:{ref}"]=dict(request_pct=d,p95_pct=p,wins=wins,passes=within and d< -5 and wins>=3 and p<=0)
    return dict(arms=arms,comparisons=comparisons,within=within,limits=limits,pins=pins,reference=PARENT)


if __name__=="__main__":
    import sys
    if not __debug__:raise RuntimeError("evidence requires assertions")
    print(json.dumps(audit(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
