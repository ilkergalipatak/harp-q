"""Join actual aligned clocks, independent high losses, exact HARP states and native repeats."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import numpy as np
from harpq.conditional_up import CAL_INPUT
from harpq.integrity import sha256_file as H
from harpq.mixtral_wsl import verify_admission
from launch_lane_replication import CELLS,GPU,PARENT
try:
    from harpq.host_extents import validate_host_step
    from harpq.reclaim_trial import scope_result,native_steps
    from harpq.lane_replication import ROWS,panel_rows,check_inputs,compare
    from harpq.replication_quality import quality_pair
except ModuleNotFoundError as exc:
    if exc.name not in {"harpq."+n for n in ("host_extents","reclaim_trial","lane_replication","replication_quality")}:raise
    from host_extents import validate_host_step
    from reclaim_trial import scope_result,native_steps
    from lane_replication import ROWS,panel_rows,check_inputs,compare
    from replication_quality import quality_pair

DESIGN="827f855275a1609470d1aa5d3cb7fe478ebecdd8287461758b663a59005adc5e"
HIGH="77323a882a4c1246ca8559fb23d759fa86bd37081d3edfafa2a84ad26eb3f640"
INSTR="0413430d0812d46568a50588ee307f4fabcea2b5fffe9c2b03353ee2836b4532"
def read(p):return json.loads(p.read_bytes())
def losses(scores,targets):
    x=scores.astype("f8");m=x.max(1)
    return m+np.log(np.exp(x-m[:,None]).sum(1))-x[np.arange(9),targets]


def audit(root,gq,high,inputs):
    assert H(inputs)==CAL_INPUT and H(gq/"report.json")==PARENT and H(root/"design.json")==DESIGN
    ids=np.fromfile(inputs,"<i8").reshape(64,64)
    parent=read(gq/"report.json")["pins"];design=read(root/"design.json")
    assert design["cells"]==list(CELLS) and design["parent"]==PARENT
    assert design["inputs"]==CAL_INPUT and design["rows"]=={str(k):v for k,v in check_inputs(ids).items()}
    assert all(H(root/n)==p for n,p in design["source"].items())
    assert H(high/"result.json")==HIGH;v=read(high/"result.json")
    assert v["inputs"]==CAL_INPUT and H(high/"graph.npz")==v["output"]
    with np.load(high/"graph.npz",allow_pickle=False) as z:
        high_losses=z["lz"][:,15:24].astype("f8")-z["known"][:,15:24].astype("f8")
    assert high_losses.shape==(64,9) and np.isfinite(high_losses).all()
    pins={};scopes=set();limits={};boards={};arms={k:{} for k in ("py","cpp","q4")}
    bills={k:{} for k in arms};states={};qraw={};top={};nll={};repeats={};warm=0;materialized=[]
    def pin(p):
        value=H(p);pins[str(p.relative_to(root))]=value;return value
    def budget(cell,v):
        s=read(cell/"scope.json");pin(cell/"scope.json")
        assert s["status"]==0 and s["after"]["scope"]==v["scope"] not in scopes
        scopes.add(v["scope"]);lim=scope_result(s["before"],s["after"])
        assert 0<v["host"]<=lim["peak"] and v["gpu"]==GPU and v["envelope"]==[1536<<20,0]
        verify_admission(GPU,v["idle"]);limits[cell.name]=lim
        board=cell/"board.csv";pin(board)
        samples=[row.split(", ") for row in board.read_text().splitlines()]
        assert samples and all(u==GPU and m.isdecimal() for u,m in samples)
        boards[cell.name]=max(int(m) for _,m in samples);return boards[cell.name]
    for name in CELLS:
        cell=root/name;kind,k,num=name.split(".");k,num=int(k),int(num)
        if kind=="h":
            key="cpp" if k==2 else "py";tag=f"a.{k}.{num%2}/worker.json"
            assert H(gq/tag)==parent[tag];old=read(gq/tag)
            p=cell/"worker.json";v=read(p);pin(p);budget(cell,v)
            for f in ("old","opened","inputs","startup","limit","envelope","gpu"):
                assert v[f]==old[f]
            assert (v["panel"],v["workers"],v["block"])==(num,k,num%2)
            assert 0<v["peak"]<=v["limit"]==2560<<20 and len(v["rows"])==3
            p=cell/"scores.f32";pin(p);y=np.fromfile(p,"<f4").reshape(3,9,32000);assert np.isfinite(y).all()
            for i,(r,row) in enumerate(zip(v["rows"],(4,*panel_rows(num)),strict=True)):
                assert r["row"]==row and r["warm"]==(not i) and len(r["steps"])==9
                for j,s in enumerate(r["steps"]):
                    bill=s["gates"][0]+s["common"][0]
                    if not i:
                        assert s["guest"]>=bill
                        expected=old["rows"][0]["steps"][j]["hashes"];warm+=1
                    else:
                        expected=states.setdefault((row,j),s["hashes"])
                    validate_host_step(s if i else dict(s,guest=bill),j,expected)
                    assert s["reserved"]<=v["peak"] and sha256(y[i,j]).hexdigest()==expected[0]
                if i:
                    steps=r["steps"];ms=[s["ns"]/1e6 for s in steps]
                    arms[key][row]=(sum(ms)/1000,ms[1:])
                    bills[key][row]=[s["guest"] for s in steps];assert sum(bills[key][row])==23234347008
                    nll[key,row]=losses(y[i],ids[row,16:25]);top[key,row]=y[i].argmax(1)
                    materialized.extend(abs(nll[key,row]-high_losses[row]))
        else:
            p=cell/"receipt.json";v=read(p);pin(p);board=budget(cell,v)
            assert (v["row"],v["period"],v["replication"],v["peak"],v["layers"])==(num,k,True,board,14)
            assert v["ids"]==CAL_INPUT and v["instrument"]==INSTR
            assert v["pins"]=="08d383e8edaf62ea6bdf18788f53301120a23b435e87443b74f632991df73fc3"
            assert v["wire"]==sha256(" ".join(map(str,ids[num])).encode()).hexdigest()
            assert int((cell/"cold-pages").read_text())==1066514;pin(cell/"cold-pages")
            for n,f in (("raw.f32","raw"),("native.log","log"),("board.csv","board")):assert pin(cell/n)==v[f]
            assert qraw.setdefault(num,v["raw"])==v["raw"]
            log=(cell/"native.log").read_text();assert re.findall(r"offloaded (\d+)/33 layers to GPU",log)==["14"]
            ms,io=native_steps(log);assert v["ms"]==ms[1:]
            scores=np.fromfile(cell/"raw.f32","<f4").reshape(64,32000);assert np.isfinite(scores).all()
            y=scores[15:24]
            if k:repeats[num]=dict(request_s=sum(ms)/1000,decode_median_ms=float(np.median(ms[1:])))
            else:
                arms["q4"][num]=(sum(ms)/1000,ms[1:]);bills["q4"][num]=io
                nll["q4",num]=losses(y,ids[num,16:25]);top["q4",num]=y.argmax(1)
    assert len(scopes)==18 and set(repeats)=={40,47} and warm==72 and len(states)==72
    for row in ROWS:
        assert np.array_equal(nll["cpp",row],nll["py",row]) and np.array_equal(top["cpp",row],top["py",row])
    error=max(materialized);assert error<=.004,("high reference mismatch",error)
    within=max(boards.values())<=2560 and all(not v["over"] for v in limits.values())
    metrics={}
    for key,data in arms.items():
        req=np.array([data[i][0] for i in ROWS]);dec=np.array([data[i][1] for i in ROWS]);io=np.array([bills[key][i] for i in ROWS])
        names=[n for n in CELLS if (n.startswith("q.") if key=="q4" else n.startswith("h.2." if key=="cpp" else "h.0."))]
        metrics[key]=dict(request_s=req.tolist(),median_s=float(np.median(req)),decode_ms=np.quantile(dec,[.5,.95]).tolist(),
                          decode_mean_ms=float(dec.mean()),mean_request_B=float(io.sum(1).mean()),mean_decode_B=float(io[:,1:].mean()),
                          host=max(limits[n]["peak"] for n in names),board=max(boards[n] for n in names))
    quality=quality_pair(*[np.stack([nll[key,r] for r in ROWS]) for key in ("cpp","q4")])
    quality.update(top1_agreement=sum(int((top["cpp",r]==top["q4",r]).sum()) for r in ROWS),targets=72,high_max_abs=float(error))
    return dict(metrics=metrics,internal=compare(arms["cpp"],arms["py"],within),external=compare(arms["cpp"],arms["q4"],within),
                quality=quality,within=within,repeats=repeats,limits=limits,board=boards,pins=pins,design=DESIGN)


if __name__=="__main__":
    import sys
    if not __debug__:raise RuntimeError("evidence requires assertions")
    print(json.dumps(audit(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
