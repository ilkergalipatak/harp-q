"""Rebuild symmetric-cgroup results from actual clocks, guest reads, old scores and lifetime peaks."""
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
from harpq.conditional_up import CAL_INPUT
from harpq.integrity import sha256_file as H
from harpq.mixtral_wsl import verify_admission
try:
    from harpq.reclaim_trial import native_steps,scope_result
except ModuleNotFoundError as exc:
    if exc.name!="harpq.reclaim_trial":raise
    from reclaim_trial import native_steps,scope_result
try:
    from harpq.thin_step import verify_packed
except ModuleNotFoundError as exc:
    if exc.name!="harpq.thin_step":raise
    from thin_step import verify_packed

GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
NATIVE="9c99ab4daf7951b89eedf112c423c248a9250d6d393da0b4c8cc9a8a208c7deb"
PACKED="27f029efb1b2ad717edbb570f8f57793a346e0982c4e2198a42aa41a1fb7db5f"
def read(p):return json.loads(p.read_bytes())


def nll(logits,target):
    x=logits.astype("f8");m=x.max()
    return float(m+np.log(np.exp(x-m).sum())-x[target])


def summary(cases):
    ms=[m for _,t,_ in cases for m in t[1:]]
    reads=[b for _,_,r in cases for b in r[1:]]
    return dict(rows=[r for r,_,_ in cases],request_s=[sum(t)/1000 for _,t,_ in cases],
                median_s=float(np.median([sum(t)/1000 for _,t,_ in cases])),
                decode_ms=np.quantile(ms,[.5,.95]).tolist(),mean_ms=float(np.mean(ms)),
                decode_read_B=float(np.mean(reads)),request_B=[sum(r) for _,_,r in cases])


def audit(root,whole,inputs,host=False):
    assert H(inputs)==CAL_INPUT
    ids=np.fromfile(inputs,"<i8").reshape(64,64)
    p=whole/"packed-vocab/report.json";assert H(p)==PACKED;ph=read(p)["receipts"]
    p=whole/"tight/report-with-verdict.json";assert H(p)==NATIVE;pn=read(p)["receipts"]
    pins={};scopes=set();limits={};boards={}
    def pin(p):
        h=H(p);pins[str(p.relative_to(root))]=h;return h
    def scope(cell,p,v):
        s=read(cell/"scope.json");pin(cell/"scope.json");pin(p)
        assert s["status"]==0 and s["after"]["scope"]==v["scope"] not in scopes
        scopes.add(v["scope"]);limits[cell.name if cell.parent==root else "host/"+cell.name]=scope_result(s["before"],s["after"])
        assert v["gpu"]==GPU and v["envelope"]==[1536<<20,0] and 0<v["host"]<=s["after"]["peak"]
        verify_admission(GPU,v["idle"])
        board=cell/"board.csv";pin(board)
        rows=[s.split(", ") for s in board.read_text().splitlines()]
        assert rows and all(u==GPU and m.isdecimal() for u,m in rows)
        peak=max(int(m) for _,m in rows);assert peak>0
        boards[str(cell.relative_to(root))]=peak
        return peak
    native=[];native_loss={};harp_loss={};harp_top=[];native_best={}
    for period in (0,1):
        cases=[]
        for row in (range(4) if not period else reversed(range(4))):
            cell=root/f"q.{period}.{row}";p=cell/"receipt.json";v=read(p);bp=scope(cell,p,v)
            old=whole/f"tight/qfour/{period}.{row}/receipt.json"
            assert H(old)==pn[str(old.relative_to(whole/"tight"))]
            o=read(old);assert v["scope"]!=o["scope"]
            for k in ("row","period","gpu","ids","layers","wire","raw","pins"):assert v[k]==o[k]
            assert v["instrument"]=="0413430d0812d46568a50588ee307f4fabcea2b5fffe9c2b03353ee2836b4532"
            assert v["ids"]==CAL_INPUT and v["wire"]==sha256(" ".join(map(str,ids[row])).encode()).hexdigest()
            assert int((cell/"cold-pages").read_text())==1066514 and v["peak"]==bp
            for n,k in (("native.log","log"),("board.csv","board"),("raw.f32","raw")):assert pin(cell/n)==v[k]
            log=(cell/"native.log").read_text()
            assert re.findall(r"offloaded (\d+)/33 layers to GPU",log)==["14"]
            ms,io=native_steps(log);assert v["ms"]==ms[1:]
            scores=np.fromfile(cell/"raw.f32","<f4").reshape(64,32000);assert np.isfinite(scores).all()
            for j in range(9):
                loss=nll(scores[15+j],ids[row,16+j]);assert native_loss.setdefault((row,j),loss)==loss
                native_best[row,j]=int(scores[15+j].argmax())
            cases.append((row,ms,io))
        native.append(summary(cases))
    methods={}
    for arm in (["packed","host"] if host else ["packed"]):
        cases=[];matches=0
        check=verify_packed
        if arm=="host":
            try:from harpq.host_extents import validate_host_step
            except ModuleNotFoundError as exc:
                if exc.name!="harpq.host_extents":raise
                from host_extents import validate_host_step
            check=validate_host_step
        for b in (0,1):
            cell=(root if arm=="packed" else root/"host")/f"h.{b}"
            p=cell/f"{b}.{arm}.json";v=read(p);scope(cell,p,v)
            old=whole/f"packed-vocab/{b}.packed.json";assert H(old)==ph[old.name]
            o=read(old);assert o["scope"]!=v["scope"]
            for k in ("old","inputs","gpu","block","opened","limit","envelope"):assert v[k]==o[k]
            assert v["block"]==b and v["inputs"]==CAL_INPUT and v["startup"]["paid"]==182312960 and v["startup"]["calls"]==67
            assert 0<v["peak"]<=v["limit"]==2560<<20
            if arm=="host":
                raw=cell/"scores.f32";pin(raw);slab=np.fromfile(raw,"<f4").reshape(3,9,32000);assert np.isfinite(slab).all()
            for i,(row,ref) in enumerate(zip(v["rows"],o["rows"],strict=True)):
                assert (row["row"],row["warm"])==(ref["row"],ref["warm"])==((4,2*b,2*b+1)[i],not i)
                times=[];io=[]
                for j,(s,prior) in enumerate(zip(row["steps"],ref["steps"],strict=True)):
                    bill=s["common"][0]+s["gates"][0]
                    if not i:assert s["guest"]>=bill
                    check(s if i else dict(s,guest=bill),j,prior["hashes"]);matches+=1
                    assert s["reserved"]<=v["peak"]
                    if arm=="host":
                        y=slab[i,j];assert sha256(y).hexdigest()==s["hashes"][0]
                        if i:
                            key=(row["row"],j)
                            harp_loss[key]=nll(y,ids[key[0],16+j]);harp_top.append(y.argmax()==native_best[key])
                    times.append(s["ns"]/1e6);io.append(s["guest"])
                if i:cases.append((row["row"],times,io))
        assert matches==54
        methods[arm]=dict(summary(cases),matches=matches)
    result=dict(methods=methods,native=native,limits=limits,board=boards,pins=pins,
                qualified=all(not v["over"] for v in limits.values()) and max(boards.values())<=2560)
    if host:
        a,b=methods["host"],methods["packed"]
        delta=100*(a["median_s"]/b["median_s"]-1);wins=sum(x<y for x,y in zip(a["request_s"],b["request_s"],strict=True))
        assert a["rows"]==b["rows"]==list(range(4)) and a["request_B"]==[23234347008]*4 and b["request_B"]==[26438270976]*4
        assert len(harp_loss)==len(native_loss)==36 and harp_loss.keys()==native_loss.keys()
        result.update(request_delta=delta,wins=wins,p95_delta=100*(a["decode_ms"][1]/b["decode_ms"][1]-1),
                      host_gain=bool(result["qualified"] and delta < -5 and wins>=3 and a["decode_ms"][1]<=b["decode_ms"][1]),
                      quality=dict(targets=36,harp_ppl=float(np.exp(np.mean(list(harp_loss.values())))),
                                   q4_ppl=float(np.exp(np.mean(list(native_loss.values())))),top1_agreement=int(sum(harp_top))))
    return result


if __name__=="__main__":
    import argparse
    if not __debug__:raise RuntimeError("evidence requires assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("study","whole","inputs"):ap.add_argument(k,type=Path)
    ap.add_argument("--host",action="store_true");a=ap.parse_args()
    print(json.dumps(audit(a.study,a.whole,a.inputs,a.host),sort_keys=True,allow_nan=False))
