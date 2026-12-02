"""Replay source-only Marian KV and physical band receipts without a GPU or weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from audit_marian_bands import GPU,read,require
from harpq.integrity import sha256_file
from harpq.marian_band_cache import FILE,RAM,FRAME_PAIR,CODE
from harpq.marian_full_stream import ME1
from harpq.marian_generate import cap
from harpq.marian_live_gap import changed_layers,schedule,tiers
from harpq.mixtral_wsl import verify_admission

GOLD="01a6477461fe25c51dfe93d7e627399faf3b7aaf5d7a3c5bc65fd2255092557c"


def vals(row,key):return [s[key] for s in row["steps"]]


def inputs(r):return [vals(row,"token") for row in r["rows"]]


def canonical(x):return (json.dumps(x,separators=(",",":"))+"\n").encode()


def inspect(d,tag,m,gold):
    r=json.loads((d/(tag+".json")).read_bytes());matched=tag.startswith("matched-")
    require((r["arm"],r["gpu"],r["cap"],r["swap"])==("matched" if matched else tag,GPU,4<<30,0)
            and 0<r["peak"]<=r["cap"] and r["device_reserved"]>0 and len(r["rows"])==12,"scope or source count")
    verify_admission(GPU,r["idle"])
    if matched:require(r["history"]==sha256(canonical(inputs(r))).hexdigest(),"wrong matched inputs")
    else:require(r["history"] is None,"unexpected supplied history")
    totals=[]
    for row,src,base,flow in zip(r["rows"],m["source_ids"],gold["rows"],gold["flows"],strict=True):
        steps=row["steps"];ids=vals(row,"pred");used=vals(row,"token")
        require(src==row["src"]==base["src"] and row["hidden"]==base["hidden"]==row["end_hidden"]
                and row["encode"]==flow["encode"] and row["guest_encode"]>=sum(v[1] for v in row["encode"]),
                "encoder or hidden state changed")
        require(used[0]==58100 and len(used)<=cap(len(src)) and all(0<=i<58101 for i in used+ids)
                and (matched or (used[1:]==ids[:-1] and 0 not in ids[:-1] and (ids[-1]==0 or len(ids)==cap(len(src))))),
                "feedback chain or EOS")
        stats=[0,0]
        repair=tag=="repair"
        require(len(row.get("replays",[]))==(2 if repair else 0),"missing or unexpected hidden calls")
        seq=[(row["replays"][t-2] if hidden else steps[t],t,hidden) for t,hidden in schedule(len(steps),repair)]
        for s,_,_ in seq:
            require(len(s["calls"])==6 and all(len(s[k])==6 for k in ("self","new","cross"))
                    and all(len(bytes.fromhex(h))==32 for h in [s["score"],*s["self"],*s["new"],*s["cross"]]),
                    "invalid score/KV witness")
        for l in range(6):
            calls=[s["calls"][l] for s,_,_ in seq];bands=[c["band"] for c in calls]
            skips=[not hidden and (tag,l) in (("early",0),("repair",0),("late",5)) and t in (2,3)
                   for _,t,hidden in seq]
            for c,b,skip,src_tier in zip(calls,bands,skips,tiers(bands,skips),strict=True):
                require(c["skip"]==skip and c["reads"]==([[b*FRAME_PAIR,FRAME_PAIR]] if src_tier==FILE else [])
                        and c["uploads"]==([CODE] if src_tier in (FILE,RAM) else []),"unexpected direct read/upload")
                stats[0]+=sum(x[1] for x in c["reads"]);stats[1]+=sum(c["uploads"])
        require(row["guest_decode"]>=stats[0],"missing guest reads");totals.append(stats)
        if tag=="intact":
            require(ids==base["ids"] and vals(row,"score")==base["scores"] and stats==base["file_h2d"]
                    and bytes(c["band"] for s in steps for c in s["calls"]).hex()==base["bands"],"intact mismatch")
    return r,totals


def audit(d,g,*,intact_only=False):
    m=read(g/"manifest.json",ME1);gold=read(g/"stream.json",GOLD)
    original,old_bill=inspect(d,"intact",m,gold)
    scopes={"intact":original};cases={}
    for arm in (() if intact_only else ("early","late")):
        w,bill=inspect(d,arm,m,gold);scopes[arm]=w;ctrl=original
        if inputs(w)!=inputs(original):
            name="matched-"+arm;ctrl,_=inspect(d,name,m,gold);scopes[name]=ctrl
        require(inputs(ctrl)==inputs(w),"need healthy model on same actual inputs")
        cases[arm]=[]
        for q,(a,b,h) in enumerate(zip(w["rows"],ctrl["rows"],original["rows"],strict=True)):
            aa,bb,hh=(r["steps"] for r in (a,b,h))
            require(len(aa)>=5 and aa[:2]==hh[:2],"no complete gap or different before gap")
            # Every available healthy common prefix must match before different tokens are consumed.
            for x,y in zip(bb,hh):
                if x["token"]!=y["token"]:break
                require(x==y,"healthy model changed on same prefix")
            comp=[dict(score=x["score"]==y["score"],
                       **{k:changed_layers(x[k],y[k]) for k in ("self","new","cross")})
                  for x,y in zip(aa,bb,strict=True)]
            first=next((t for t,(x,y) in enumerate(zip(vals(a,"pred"),vals(h,"pred"))) if x!=y),None)
            cases[arm].append(dict(q=q,first_prediction_diff=first,consumed_changed=vals(a,"token")!=vals(h,"token"),
                                   states=comp,file_h2d=bill[q],file_h2d_delta=[v-u for v,u in zip(bill[q],old_bill[q])]))
    require(len({w["group"] for w in scopes.values()})==len(scopes) and len({w["boot"] for w in scopes.values()})==1,
            "reused scope or reboot")
    return dict(healthy_score_rows=sum(len(r["steps"]) for r in original["rows"]),cases=cases,
                runs={k:sha256_file(d/(k+".json")) for k in scopes})


def recovery(d,g,previous):
    m=read(g/"manifest.json",ME1);gold=read(g/"stream.json",GOLD)
    old=read(previous/"intact.json","3bd0b22959836cc431be32c69c02bc811453ab27487a17cd003baec71034e6bb")
    er=read(previous/"early.json","076900350b0deb0dd44de8b8925b48fb08449dd55f11d4920a3d98c267541b03")
    intact,base=inspect(d,"intact",m,gold);w,bills=inspect(d,"repair",m,gold)
    require(len({r["group"] for r in (w,intact,er,old)})==4 and len({r["boot"] for r in (w,intact,er,old)})==1,
            "reused worker or reboot")
    def semantic(x):return ([x[k] for k in ("token","pred","score","self","new","cross")],
                            [c["band"] for c in x["calls"]])
    cases=[]
    for q,row in enumerate(w["rows"]):
        a=row["steps"];h=intact["rows"][q]["steps"];e=er["rows"][q]["steps"];re=row["replays"]
        require(h==old["rows"][q]["steps"] and a[:4]==e[:4] and vals(row,"token")==vals(intact["rows"][q],"token"),
                "not the sealed intact and actually emitted early history")
        require(all(semantic(x)==semantic(y) for x,y in zip(re,h[2:4],strict=True)) and
                all(semantic(x)==semantic(y) for x,y in zip(a[4:],h[4:],strict=True)),
                "two-step repair did not rejoin intact scores, routing and all caches")
        def traffic(steps):
            return [sum(n for s in steps for c in s["calls"] for _,n in c["reads"]),
                    sum(sum(c["uploads"]) for s in steps for c in s["calls"])]
        require(traffic(re+a)==bills[q],"unreconciled hidden or visible transfers")
        eb=traffic(e)
        cases.append(dict(q=q,restored=len(a)-4,replayed=len(re),hidden_traffic=traffic(re),
                          bill_vs_early=[v-u for v,u in zip(bills[q],eb)],
                          bill_vs_intact=[v-u for v,u in zip(bills[q],base[q])]))
    return dict(cases=cases,runs={tag:sha256_file(d/(tag+".json")) for tag in ("intact","repair")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("gold",type=Path)
    p.add_argument("--intact-only",action="store_true");p.add_argument("--make-matched",choices=("early","late"))
    p.add_argument("--repair-against",type=Path)
    a=p.parse_args()
    if a.make_matched:
        m=read(a.gold/"manifest.json",ME1);g=read(a.gold/"stream.json",GOLD)
        before,_=inspect(a.study,"intact",m,g);w,_=inspect(a.study,a.make_matched,m,g)
        if inputs(w)!=inputs(before):
            with (a.study/("matched-"+a.make_matched+"-ids.json")).open("xb") as f:f.write(canonical(inputs(w)))
    elif a.repair_against:print(json.dumps(recovery(a.study,a.gold,a.repair_against),sort_keys=True,allow_nan=False))
    else:print(json.dumps(audit(a.study,a.gold,intact_only=a.intact_only),sort_keys=True,allow_nan=False))
