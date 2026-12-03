"""Prove the two engines differ by exactly the registered physical fd/offset/length set."""
import json
import os
from pathlib import Path
from harpq.integrity import sha256_file as H
from harpq.mistral_gguf_control import layout
from screen_ram_exchange import extents,INDEX
from exchange_receipt import DESIGN
from exchange_addresses import compare_reads,device_totals,guarded_window
from audit_ram_exchange import cell,load,PARENT


def audit(root,ex,fr):
    assert H(root/"design.json")==H(ex/"design.json")==DESIGN
    assert H(ex/"report.json")== (root/"clock.sha256").read_text().strip()
    assert load(ex/"report.json")["parent"]==PARENT
    idx=Path(os.environ["TWIN"])/"common.json";assert H(idx)==INDEX
    meta=load(idx);catalog=extents(meta["rows"],meta["size"]);spec=layout();d=load(root/"design.json")
    donors=[("common",*catalog[spec[n][0]]) for n in d["donors"]]
    assert [n for _,_,n in donors]==list(d["donors"].values())
    size=d["group_bytes"];take=[("coupled",r//8*size,size) for r in d["rows"]]
    assert len(set(take))==99 and len(set(donors))==22 and sum(x[2] for x in donors)==99*size
    guarded=(root/"guard.ns").exists()
    if guarded:assert (root/"guard.ns").read_text()=="10000000\n"
    activities=[];addresses=[];pins={};qualified=[]
    for swap in range(2):
        q=cell(root,fr,swap,0);qualified.append(q["scope"])
        folder=root/f"x.{swap}.0";worker=load(folder/"worker.json")
        events=[json.loads(l) for l in (folder/"addresses.jsonl").open()]
        assert [(r,j) for r,j,*_ in events]==[(r,j) for r in (40,41) for j in range(9)]
        assert all(len(x)==(6 if guarded else 5) for x in events)
        if guarded:assert all(x[5][2:4]==x[2:4] for x in events)
        windows=[guarded_window(x[5],10000000) if guarded else tuple(x[2:4]) for x in events]
        with (folder/"gpu.tsv").open() as gpu:
            copies=device_totals(windows,gpu)
        for (r,j,a,b,reads,*_),sent in zip(events,copies,strict=True):
            x=worker["rows"][r-39]["steps"][j]
            assert x["ns"]==b-a and sum(n for _,_,n in reads)==x["guest"]
            for common,bill in ((True,x["common"]),(False,x["gates"])):
                selected=[n for k,off,n in reads if (k=="common")==common]
                assert [sum(selected),len(selected)]==bill
            assert sent==x["projection_h2d"][0]+x["gates"][0]+(x["pair_hits"][0] if swap else 0)
        activities.append(copies);addresses.append([l[4] for l in events])
        pins[str(swap)]=dict(q["pins"],addresses=H(folder/"addresses.jsonl"),gpu=H(folder/"gpu.tsv"))
    assert qualified[0]!=qualified[1] and activities[0]==activities[1]
    for i,(base,candidate) in enumerate(zip(*addresses,strict=True)):
        cold=i%9==0
        compare_reads(base,candidate,[] if cold else donors,[] if cold else take)
    return dict(design=DESIGN,clock=H(ex/"report.json"),guard_ns=10000000 if guarded else 0,
                steps=18,identical_prefills=2,
                exact_donor_and_recipient_sets=16,added=len(donors)*16,removed=len(take)*16,
                h2d_per_arm=sum(activities[0]),pins=pins)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    print(json.dumps(audit(*(Path(os.environ[k]) for k in ("AD","EX","FR"))),sort_keys=True))
