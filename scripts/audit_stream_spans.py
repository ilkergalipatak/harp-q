"""Audit wall-clock coverage from raw private CPU and device activities, never additive samples."""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file as digest
from harpq.mixtral_wsl import verify_admission
try:
    from harpq.stream_spans import partition
    from harpq.reclaim_trial import scope_result
    from harpq.host_extents import validate_host_step
except ModuleNotFoundError as exc:
    if exc.name not in ("harpq.stream_spans","harpq.reclaim_trial","harpq.host_extents"):raise
    from stream_spans import partition
    from reclaim_trial import scope_result
    from host_extents import validate_host_step

PIN="84e1643fd48e879726293ef41eff4eb6a201d272e920af475137fee6c1f4313a"
GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"


def read(p):return json.loads(p.read_bytes())


def audit(study,reference):
    assert digest(reference/"report.json")==PIN
    old=read(reference/"report.json");assert old["qualified"]
    all_steps=[];pins={};peaks=[];scopes=set()
    for block in (0,1):
        cell=study/f"b.{block}";tag=f"host/h.{block}/{block}.host.json"
        assert digest(reference/tag)==old["pins"][tag]
        base=read(reference/tag);worker=read(cell/"worker.json")
        for k in ("block","old","inputs","gpu","opened","startup","limit","envelope"):
            assert worker[k]==base[k],k
        verify_admission(GPU,worker["idle"])
        assert worker["gpu"]==GPU and worker["scope"] not in scopes | {base["scope"]}
        scopes.add(worker["scope"]);s=read(cell/"scope.json")
        assert s["status"]==0 and s["after"]["scope"]==worker["scope"]
        lim=scope_result(s["before"],s["after"])
        board=[l.split(", ") for l in (cell/"board.csv").read_text().splitlines()]
        assert board and all(u==GPU and m.isdecimal() for u,m in board)
        peaks.append([lim,max(int(m) for _,m in board),worker["peak"]])
        assert digest(cell/"scores.f32")==old["pins"][f"host/h.{block}/scores.f32"]
        cpu=[json.loads(l) for l in (cell/"cpu.jsonl").open()]
        assert [(r,j) for r,j,*_ in cpu]==[(r,j) for r in (2*block,2*block+1) for j in range(9)]
        starts=[x[2] for x in cpu];ends=[x[3] for x in cpu]
        assert all(ends[i]<starts[i+1] for i in range(17))
        gpu=[[] for _ in starts]
        for line in (cell/"gpu.tsv").open():
            a,b,n,label=line.rstrip("\n").split("\t");a,b,n=map(int,(a,b,n))
            i=bisect_right(starts,a)-1
            assert b>a>0 and n>=0
            if i<0 or a>=ends[i]:
                assert i+1==len(starts) or b<=starts[i+1], "GPU event crosses first boundary"
                continue  # evidence transfers after the clock, input before the clock
            assert b<=ends[i],"GPU event crosses end boundary"
            kind=label if label in ("h2d","other_copy","memset") else (
                "expand" if label in ("emit","expand") else "compute")
            gpu[i].append((kind,a,b,n))
        for i,(r,j,a,b,host) in enumerate(cpu):
            idx=r-2*block+1
            row=worker["rows"][idx];ref=base["rows"][idx]
            assert row["row"]==ref["row"]==r and not row["warm"] and not ref["warm"]
            step=row["steps"][j];previous=ref["steps"][j]
            validate_host_step(step,j,previous["hashes"])
            assert step["ns"]==b-a
            reads=[n for k,_,_,n in host if k=="read"]
            checks=896+(0 if j in (4,5,6) else 224)
            counts=Counter(k for k,*_ in host)
            assert counts==dict(read=sum(z[1] for z in (step["common"],step["gates"])),
                                common_sha=step["common"][1],check=checks,crc=8*checks,sha=8*checks)
            assert sum(reads)==step["guest"]==previous["guest"]
            dc=Counter(k for k,*_ in gpu[i])
            h2d=sum(n for k,_,_,n in gpu[i] if k=="h2d")
            bill=step["gates"][0]+step["projection_h2d"][0]
            assert bill<=h2d<=bill+(2<<20) and dc["expand"]==613 and dc["compute"]>0,(h2d,bill,dc)
            p=partition(a,b,[(k,s,e) for k,s,e,_ in [*host,*gpu[i]]])
            all_steps.append(dict(row=r,step=j,baseline=previous["ns"],h2d=h2d,activity=dict(dc),**p))
        for name in ("scope.json","worker.json","cpu.jsonl","gpu.tsv","board.csv","scores.f32"):
            pins[str((cell/name).relative_to(study))]=digest(cell/name)
    decode=[s for s in all_steps if s["step"]];n=len(decode);assert n==32
    sums=lambda f:sum(f(s) for s in decode)
    wall=sums(lambda s:s["wall"])
    def describe(f):
        data=[f(s)/1e6 for s in decode]
        return dict(mean_ms=float(np.mean(data)),median_ms=float(np.median(data)),
                    p95_ms=float(np.quantile(data,.95)),wall_pct=100*sums(f)/wall)
    metrics={k:describe(lambda s:s[k]) for k in ("wall","cpu","gpu","overlap","unassigned")}
    for k in sorted(decode[0]["by_kind"]):
        metrics[k]=describe(lambda s:s["by_kind"][k])
    before=np.median([s["baseline"] for s in decode]);after=np.median([s["wall"] for s in decode])
    return dict(n=n,metrics=metrics,reference=PIN,peaks=peaks,steps=all_steps,pins=pins,
                overhead_pct=100*float(after/before-1),
                within=all(not lim["over"] and board<=2560 and reserved<=2560<<20 for lim,board,reserved in peaks))


if __name__=="__main__":
    import sys
    if not __debug__:raise RuntimeError("evidence requires assertions")
    print(json.dumps(audit(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
