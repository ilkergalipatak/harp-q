"""Audit an individual GPU cell before launching the next, or join the eight sealed cells."""
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file as H
from harpq.mixtral_wsl import verify_admission
from exchange_receipt import DESIGN,check_step,original
from lane_replication import compare,panel_rows
from reclaim_trial import scope_result

PARENT="6c574383163696d4fe6bd11a4c86f415665a42f7174ecce328dae1f19a6be86a"
GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
ORDER=((0,0),(1,0),(1,1),(0,1),(0,2),(1,2),(1,3),(0,3))


def load(p):return json.loads(p.read_bytes())


def cell(root,parent,swap,block):
    assert (swap,block) in ORDER and H(root/"design.json")==DESIGN and H(parent/"report.json")==PARENT
    return checked_cell(root/f"x.{swap}.{block}",parent,block,exchange=bool(swap))


def checked_cell(cell,parent,block,*,exchange=False):
    """Common gate for a worker with incumbent semantics or the registered exchange."""
    assert block in range(4) and H(parent/"report.json")==PARENT
    tag=f"h.2.{block}";pins=load(parent/"report.json")["pins"]
    assert H(parent/tag/"worker.json")==pins[tag+"/worker.json"]
    old=load(parent/tag/"worker.json");v=load(cell/"worker.json")
    assert H(cell/"scores.f32")==pins[tag+"/scores.f32"]
    for k in ("workers","panel","block","opened","inputs","old","gpu","startup","envelope","limit"):
        assert v[k]==old[k],k
    assert (v["workers"],v["panel"],v["block"],v["limit"])==(2,block,block%2,2560<<20)
    assert v["gpu"]==GPU and v["envelope"]==[1536<<20,0]
    verify_admission(GPU,v["idle"]);s=load(cell/"scope.json")
    assert s["status"]==0 and s["after"]["scope"]==v["scope"]!=old["scope"]
    lim=scope_result(s["before"],s["after"])
    board=[x.split(", ") for x in (cell/"board.csv").read_text().splitlines()]
    assert board and all(u==GPU and m.isdecimal() for u,m in board)
    peak=max(int(m) for _,m in board)
    assert not lim["over"] and 0<v["host"]<=lim["peak"] and 0<v["peak"]<=2560<<20 and peak<=2560
    data={};bills={}
    for row,a,b in zip((4,*panel_rows(block)),v["rows"],old["rows"],strict=True):
        assert row==a["row"]==b["row"] and a["warm"]==b["warm"]==(row==4)
        ms=[]
        for j,x,y in zip(range(9),a["steps"],b["steps"],strict=True):
            expected=x["common"][0]+x["gates"][0]
            assert x["reserved"]<=v["peak"] and (x["guest"]>=expected if row==4 else x["guest"]==expected)
            (check_step if exchange else original)(dict(x,guest=expected),j,y["hashes"])
            # Upload ledger includes the groups served from authenticated host RAM.
            cached=x["pair_hits"][0] if exchange else 0
            assert x["projection_h2d"]==y["projection_h2d"] and x["gates"][0]+cached==y["gates"][0]
            ms.append(x["ns"]/1e6)
        if row!=4:
            data[row]=(sum(ms)/1000,ms[1:])
            bills[row]=[sum(x[k][idx] for x in a["steps"] for k in ("common","gates")) for idx in (0,1)]
    return dict(data=data,bills=bills,host=lim,board=peak,reserved=v["peak"],scope=v["scope"],
                pins={k:H(cell/k) for k in ("worker.json","scope.json","board.csv","scores.f32")})


def audit(root,parent):
    rows=[{},{}];scopes=set();out={};metrics=[]
    for swap,block in ORDER:
        v=cell(root,parent,swap,block);assert v["scope"] not in scopes;scopes.add(v["scope"])
        rows[swap].update(v["data"]);out[f"x.{swap}.{block}"]=v
    for swap,data in enumerate(rows):
        cells=[out[f"x.{swap}.{b}"] for b in range(4)]
        bills=[v for c in cells for v in c["bills"].values()]
        assert bills.count(bills[0])==8
        metrics.append(dict(request_s=float(np.median([a for a,_ in data.values()])),
                            decode_ms=np.quantile([x for _,d in data.values() for x in d],[.5,.95]).tolist(),
                            decode_mean_ms=float(np.mean([x for _,d in data.values() for x in d])),
                            bill=bills[0],host=max(c["host"]["peak"] for c in cells),board=max(c["board"] for c in cells)))
    assert metrics[0]["bill"][0]==metrics[1]["bill"][0]==23234347008
    assert metrics[0]["bill"][1]-metrics[1]["bill"][1]==8*77
    return dict(design=DESIGN,parent=PARENT,cells=out,metrics=metrics,comparison=compare(rows[1],rows[0],True))


if __name__=="__main__":
    import argparse
    if not __debug__:raise RuntimeError("evidence requires assertions")
    p=argparse.ArgumentParser();p.add_argument("study",type=Path);p.add_argument("parent",type=Path)
    p.add_argument("--cell",nargs=2,type=int);a=p.parse_args()
    result=cell(a.study,a.parent,*a.cell) if a.cell is not None else audit(a.study,a.parent)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
