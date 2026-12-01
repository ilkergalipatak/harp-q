"""Verify the eight physical cross-cap scopes and reproduce their paired decision."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID

import numpy as np
from audit_granite_native_cache import scope
from audit_granite_pair import ledger, read, require, slot_map, SLOTS
from granite_self_feed import feed_history, prompts, verify_choices
from harpq.granite_balanced_caps import assess, jobs, replay_steps
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from run_granite_balanced_caps import admitted, EXE, GPU, OLD, PINS


def report(ctx, d, pin):
    require(sha256_file(d/"clock.sha256")==pin,"wrong new clock ledger")
    seals=ledger(d/"clock.sha256"); older=admitted(ctx)
    ranks=read(ctx.parent.parent/"rtn-cache-v1/ranks.json",SLOTS)["frequency"]
    groups={w["group"] for old in older for w in old["workers"].values()}
    boot=None; end=0; keys=set(); workers=[]; times=[]; identities=[set(),set()]
    for i,(wave,b,arm) in enumerate(jobs()):
        tag=f"{b}/p{i}-{arm}"; out=d/tag; key=tag+"/period.json"; idle=tag+"-idle.json";keys.update((key,idle))
        a=read(d/idle,seals[idle]); verify_admission(GPU,a["gpu"])
        ident=str(UUID(a["boot"]));require(boot in (None,ident),"clock crossed boot boundary");boot=ident
        r=read(d/key,seals[key]); ref_tag=f"{b}/p1-{arm}"  # same arm at p1 in both prior cohorts
        w=older[wave]["workers"][ref_tag]; base=ctx/OLD[wave]/ref_tag
        original=read(base/"period.json",w["period"])
        require(all(r.get(k)==original.get(k) for k in ("history_sha","prompt_sha","positions","scores",
                    "routes","io","inputs","frame_certificate_sha256","input_mode","layout","read_ahead"))
                and r.get("read_ahead",False)==(arm=="ahead"),"different numerical workload or arm")
        identities[wave].add((r["history_sha"],r["scores"],r["routes"]))
        require(sha256_file(d/b/"build/native/cuda/harpq_granite_full")==EXE[b],"different executable")
        table=slot_map(ranks,True,width=1 if b=="tight" else 2)
        log,dev,_=scope(out,r,table,5,EXE[b],tight=b=="tight")
        require(dev==w["tracked_gpu"] and r["group"].startswith("run-") and r["group"] not in groups and
                json.loads((out/"scope.json").read_text())=={k:r[k] for k in ("group","host_cap","swap","exe")}
                and [x for x in log if x.startswith("GNCERT ")]==["GNCERT HQGF0001 1572904"],"bad physical scope")
        lo,hi=r["interval_ns"];require(end<=lo<hi,"overlap or reordered scopes");end=hi;groups.add(r["group"])
        hist,choices=feed_history(prompts(ctx,wave),log,32,49152)
        require(sha256(hist).hexdigest()==r["history_sha"] and hist.decode().splitlines()==r["inputs"],"feedback")
        verify_choices(np.memmap(out/"scores.bin","<f4","r").reshape(10,32,49152),choices)
        times.append(replay_steps(log,(base/"native.log").read_text().splitlines(),arm=="ahead"))
        workers.append(dict(tag=tag,wave=wave,scope=r["group"],period=seals[key],interval=[lo,hi],
                            host=r["peak"],tracked_gpu=dev,decode=w["decode"],staged=w["staged_decode"]))
    require(keys==set(seals) and all(len(v)==1 for v in identities),"unexpected ledger or cross-cap outputs")
    perf=assess(times,[x["host"] for x in workers],[x["tracked_gpu"] for x in workers])
    return dict(prior=PINS,ledger=pin,boot=boot,workers=workers,**perf)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("context",type=Path)
    p.add_argument("study",type=Path);p.add_argument("pin")
    a=p.parse_args();print(json.dumps(report(a.context,a.study,a.pin),sort_keys=True,allow_nan=False))
