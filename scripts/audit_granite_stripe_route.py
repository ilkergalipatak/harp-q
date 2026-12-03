"""Reconstruct byte-LRU decisions, independent contiguous extents, route IDs and expected output."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def verify(ok):
    if not ok:raise ValueError("physical S2 result failed independent audit")


def audit(root):
    def read(name):return json.loads((root/name).read_bytes())
    screen=read("screen.json");points=read("points.json")
    for n,pin in screen["pins"].items():verify(sha256((root/n).read_bytes()).hexdigest()==pin)
    table=(root/"choices.bin").read_bytes();summary={}
    for arm in "ABC":
        report=read("live-"+arm+".json");cases=report["cases"];lru=[];sizes={};total=peak=0
        verify(len(cases)==len(points)==4 and report["arm"]==arm and report["host_cap"]==4<<30
               and report["gpu_cap"]==1<<30 and report["gpu_reserved_peak"]<=1<<30
               and report["host_peak"]<=4<<30 and report["control_bytes"]==65536+64*(arm=="C"))
        result=[]
        for i,(case,pt) in enumerate(zip(cases,points,strict=True)):
            if pt["t"]==32:lru.clear();sizes.clear();total=0
            verify((pt["panel"],pt["t"],screen["expected"][i][arm])==(case["panel"],case["t"],case["output"]))
            ev=iter(case["events"]);bills=[[0,0,0,0] for _ in range(2)]
            for rank,e in enumerate(pt["ids"]):
                for side,cols in enumerate((1024,512)):
                    for stage in range(4):
                        selected=(list(range(8)) if stage<3 or (arm=="B" and rank<2) else
                                  [r for r in range(8) if table[2*e+side]&(1<<r)] if arm=="C" and rank<4 else [])
                        body=cols*(40 if stage==0 else 32)
                        f=body+4096  # these two dimensions have no partial payload page
                        miss=[]
                        for r in selected:
                            k=(e,side,stage,r)
                            if k not in sizes:miss.append(r)
                            else:lru.remove(k);lru.append(k)
                        ranges=[]
                        for r in miss:
                            if ranges and sum(ranges[-1])==r*f:ranges[-1][1]+=f
                            else:ranges.append([r*f,f])
                            while total+body>10<<20:total-=sizes.pop(lru.pop(0))
                            k=(e,side,stage,r);lru.append(k);sizes[k]=body;total+=body;peak=max(peak,total)
                        verify(next(ev)==[e,side,stage,selected,miss,ranges,body*len(miss)])
                        bill=bills[int(stage==3)]
                        for j,x in enumerate((len(selected)*body,len(miss)*f,len(miss)*body,len(ranges))):bill[j]+=x
            verify(next(ev,None) is None and bills[1][0]==(0 if arm=="A" else 786432))
            result.append(bills)
        verify(peak==report["cache_peak"])
        combined=[[sum(b[k][j] for b in result) for j in range(4)] for k in range(2)]
        summary[arm]=dict(base=combined[0],suffix=combined[1],cache_peak=peak,per_token=result,
                          gpu_reserved_peak=report["gpu_reserved_peak"],host_peak=report["host_peak"])
    for label,panel in screen["panels"].items():
        verify(label in ("A","B") and len(panel["windows"])==8)
        verify(all(sum(w[k] for w in panel["windows"])==panel["total"][k] for k in "ABC"))
        verify(panel["wins"]==sum(w["C"]<w["B"] for w in panel["windows"]))
        verify(panel["delta"]==1-panel["total"]["C"]/panel["total"]["B"])
    verify(screen["passes"]==all(v["wins"]>=6 and v["delta"]>=.05 for v in screen["panels"].values()))
    return dict(matched_cases=12,arms=summary,bill_fields=["requested_body","file","h2d","reads"],
                quality_pass=screen["passes"],panels=screen["panels"],endpoint_rows=screen["endpoint_expert_rows"])


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
