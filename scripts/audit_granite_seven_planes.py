"""Check the exact byte contribution of shared W6 vs shared W8 on all seven pairs."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_live_ready import OLD,SLOTS,read,require
from harpq.granite_live_ready import geometry
from harpq.granite_native_cache import slot_map
from harpq.granite_seven import pair_view
from harpq.granite_seven_planes import stage_bills,tally
from run_granite_live_ready import MAPS,PANEL,digest

def explain(study,pin):
    primary=read(study/"final.json",pin);q=read(study/"qualification.json",primary["qualification"])
    require(primary["exact"] is True and primary["clock_scopes"]==56 and primary["qual_scopes"]==14
            and primary["clock"]==digest(study/"clock.sha256"),"invalid clock")
    ctx=study.parent;old=ctx/"cert-clock-v1";workers=read(old/"qualification.json",OLD)["workers"]
    panel=read(old/"panel.json",PANEL)["prompts"];freq=read(ctx.parent.parent/"rtn-cache-v1/ranks.json",SLOTS)["frequency"]
    def charge(d):return [sum(geometry(p,0,d)[k] for p in (0,1)) for k in (1,2)]
    base=charge(3);ext=[x-y for x,y in zip(charge(4),base,strict=True)]
    result={}
    for b in MAPS:
        table=np.frombuffer(slot_map(freq,True,width=1 if b=="tight" else 2),"u1").reshape(24,32)
        total=np.zeros((3,3),"i8");details={}
        for wave in (0,1):
            ref=old/b/f"qB-{wave}";r=read(ref/"period.json",workers[b+f"/qB-{wave}"]["period"])
            require(digest(ref/"routes.bin")==r["routes"],"changed reference routes")
            routes=np.memmap(ref/"routes.bin","<i4",mode="r").reshape(10,32,24,8)
            for h in (range(1,4) if wave==0 else range(4,8)):
                _,w,index=pair_view(panel,h);require(w==wave,"wrong wave")
                v=q["workers"][f"{b}/h{h}-paired"]
                c=tally(routes[index:index+2],table,15+min(v["emitted"]))
                require(int(c.sum())==v["shared"] and int(c[:,1].sum())==v["mixed"],"overlap mismatch")
                bills=stage_bills(c,base,ext)
                ser,pair=primary["budgets"][b]["pairs"][str(h)]["file_h2d"]
                require([s-p for s,p in zip(ser,pair,strict=True)]==np.sum(list(bills.values()),axis=0).tolist(),
                        "progressive decomposition does not reconcile to transfers")
                details[str(h)]=bills;total+=c
        result[b]=dict(pairs=details,by_tier_and_depth=total.tolist(),**stage_bills(total,base,ext))
    return dict(primary=pin,budgets=result,tier_order=["disk","GPU","RAM"],depth_order=["W6/W6","W6/W8","W8/W8"],
                per_suffix_or_prefix_file_h2d=[base,ext],both_repeats_same=True,latency_attribution=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("pin")
    a=p.parse_args();print(json.dumps(explain(a.study,a.pin),sort_keys=True))
