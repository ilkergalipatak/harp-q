"""Forecast post-first-emission sharing; first reproduce both prior physical byte bills."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_live_ready import OLD,SLOTS,read,require
from harpq.granite_live_ready import projection_rows,ticks
from harpq.granite_native_cache import slot_map
from run_granite_live_ready import MAPS,PANEL,digest

PILOT="9c50d6b9015b530603994cd6c103bb5f2c1a691862374f8abad77c51dc974d6a"
SEVEN="cab22c170b0a12da71f972c1c8bfeb9f92a5d689c3bd41e76a2ba874e703b2f1"

def bill(ids,choices,slots,arm):
    seen=set();file=copies=joint=0
    for step,lanes in enumerate(ticks(choices,arm)):
        joint+=len(lanes)==2
        for l in range(24):
            ranks={j:ids[j,p,l].tolist() for j,p in lanes}
            for row in projection_rows(step,l,ranks,slots,seen):
                file+=row[8];copies+=row[9]
    return [file,copies,joint]

def screen(ctx):
    old=ctx/"cert-clock-v1";workers=read(old/"qualification.json",OLD)["workers"]
    require(digest(old/"panel.json")==PANEL,"wrong prompt panel")
    pilot=read(ctx/"live-clock.xrrtTF/final.json",PILOT)["budgets"]
    seven=read(ctx/"live-seven-recovery-v1/final.json",SEVEN)["budgets"]
    freq=read(ctx.parent.parent/"rtn-cache-v1/ranks.json",SLOTS)["frequency"]
    budgets={}
    for b in MAPS:
        table=np.frombuffer(slot_map(freq,True,width=1 if b=="tight" else 2),"u1").reshape(24,32)
        pairs={}
        for wave in (0,1):
            d=old/b/f"qB-{wave}";r=read(d/"period.json",workers[f"{b}/qB-{wave}"]["period"])
            require(all(digest(d/n)==r[k] for n,k in (("scores.bin","scores"),("routes.bin","routes"))),"reference drift")
            ids=np.memmap(d/"routes.bin","<i4","r").reshape(10,32,24,8)
            choices=np.memmap(d/"scores.bin","<f4","r").reshape(10,32,49152).argmax(-1)
            for i in range(4):
                h=wave*4+i;j=2+2*i
                reference=([pilot[b]["arms"][a]["file_h2d"] for a in ("serial","paired")] if h==0
                           else seven[b]["pairs"][str(h)]["file_h2d"])
                both=[]
                for order in ([j,j+1],[j+1,j]):
                    v={a:bill(ids[order],choices[order],table,a) for a in ("serial","paired","staggered")}
                    require([v[a][:2] for a in ("serial","paired")]==reference,"incorrect physical control")
                    both.append(v)
                pairs[str(h)]=both
        orders=[]
        for k in (0,1):
            totals={a:np.sum([pairs[str(h)][k][a] for h in range(1,8)],axis=0).tolist()
                    for a in ("serial","paired","staggered")}
            wins=sum(all(v<u for u,v in zip(pairs[str(h)][k]["serial"][:2],pairs[str(h)][k]["staggered"][:2],
                                             strict=True)) for h in range(1,8))
            pct=[1-v/u for u,v in zip(totals["serial"][:2],totals["staggered"][:2],strict=True)]
            orders.append(dict(totals=totals,savings=pct,wins=wins,passes=(wins==7 and min(pct)>=.05)))
        budgets[b]=dict(pairs=pairs,orders=orders)
    return dict(prior=[PILOT,SEVEN],budgets=budgets,units=["file_bytes","h2d_bytes","joint_steps"],
                admit=all(o["passes"] for b in budgets.values() for o in b["orders"]),measured_latency=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("context",type=Path)
    print(json.dumps(screen(p.parse_args().context),sort_keys=True,allow_nan=False))
