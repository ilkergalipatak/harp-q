"""Compare paired O_DIRECT worker output with independently qualified autonomous extents."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_granite_control import read,require
from audit_granite_native_cache import SLOTS,scope
from granite_native_period import feed_history
from granite_self_feed import prompts,verify_choices
from harpq.granite_extent import span
from harpq.granite_native_cache import slot_map
from harpq.integrity import sha256_file

W6_FILE=sum(span(part,0,3)[1] for part in ("input","output"))
PREVIOUS=Path(__file__).resolve().parents[1]/"docs/evidence/granite-self-feed.sha256"


def ledger(path):
    entries=[s.split() for s in path.read_text().splitlines()]
    pins={p:h for h,p in entries}
    require(len(pins)==len(entries),"duplicate receipt")
    return pins


def validate_pairs(old,raw,obs,*,parent_offset=W6_FILE):
    require(np.array_equal(old,raw.swapaxes(3,4)),"expert projection output order, depth, tier or byte mismatch")
    file=old[...,5].sum(axis=3);h2d=old[...,6].sum(axis=(2,3,4))
    calls=np.count_nonzero(file,axis=(2,3));n=file.sum(axis=(2,3))
    offsets=((old[:,:,:,0,:,7]!=0)&(file!=0)).sum(axis=(2,3))*parent_offset
    i,t=np.indices(calls.shape)
    expect=np.stack((i,t,np.full_like(i,2),calls,calls,n,offsets),axis=-1)
    require(np.array_equal(obs,expect),"observed paired open/read count, coverage, bytes or offsets differ")
    return np.stack((calls,n,h2d),axis=-1)


def worker(root,d,b,k,pin,exe):
    old=root/"self-feed-v1"/b/f"w{k}"
    ref=read(old/"period.json",ledger(PREVIOUS)[f"{b}/w{k}/period.json"])
    r=read(d/"period.json",pin)
    require(r["layout"]=="paired" and ref["layout"]=="extents" and r["input_mode"]=="prompt-only-native"
            and all(r[v]==ref[v] for v in ("input_mode","inputs","history_sha","prompt_sha","map_sha",
                                            "positions","scores","routes")),"changed logits/routes/prompt history")
    ranks=read(root.parent.parent/"rtn-cache-v1/ranks.json",SLOTS)["frequency"]
    table=slot_map(ranks,True,width=1 if b=="tight" else 2)
    log,engine,_=scope(d,r,table,5,exe,tight=b=="tight")
    p=prompts(root,k);full,choices=feed_history(p,log,32,49152)
    require(sha256(p).hexdigest()==r["prompt_sha"] and sha256(full).hexdigest()==r["history_sha"],
            "native self-feeding or input changed")
    verify_choices(np.memmap(d/"scores.bin",dtype="<f4",mode="r").reshape(10,32,49152),choices)
    require(sha256_file(old/"io.txt")==ref["io"] and sha256_file(old/"native.log")==ref["log"],
            "unsealed old physical trace")
    def rows(lines,tag,fields):
        return np.asarray([list(map(int,v.split()[1:])) for v in lines if v.startswith(tag+" ")]).reshape(10,32,fields)
    old_io=np.loadtxt(old/"io.txt",dtype="i8").reshape(10,32,24,2,8,8)
    raw=np.loadtxt(d/"io.txt",dtype="i8").reshape(10,32,24,8,2,8)
    sums=validate_pairs(old_io,raw,rows(log,"GNRANGE",7))
    c=rows(log,"GNCACHE",6);before=rows((old/"native.log").read_text().splitlines(),"GNCACHE",6)
    require(np.array_equal(c[:,:,:2],before[:,:,:2]) and np.array_equal(c[:,:,3:5],before[:,:,3:5])
            and np.all(c[:,:,2]>=sums[:,:,1]) and np.all(c[:,:,5]>0),"residency or OS-read counter disagrees")
    lo,hi=r["interval_ns"]
    require(r["group"].startswith("run-") and 0<lo<hi,"invalid scope")
    return (r["group"],lo,hi),dict(whole=sums[2:].sum(axis=(0,1)).tolist(),
        decode=sums[2:,16:].sum(axis=(0,1)).tolist(),host_peak=r["peak"],engine_peak=engine,
        generated=8*16,full_rows=8*32,ordered_routes=8*32*24)


def report(root,d,pins):
    expected={f"{b}/{file}" for b in ("tight","wide") for file in
              ("build/native/cuda/harpq_granite_full","w0/period.json","w1/period.json")}
    require(set(pins)==expected,"incomplete native study")
    out={};groups=set();end=0
    for b in ("tight","wide"):
        exe=pins[b+"/build/native/cuda/harpq_granite_full"]
        for k in (0,1):
            path=f"{b}/w{k}";(group,start,end_ns),summary=worker(root,d/path,b,k,pins[path+"/period.json"],exe)
            require(group not in groups and start>=end,"reused or overlapping worker");end=end_ns;groups.add(group)
            out[path]=summary
    return dict(scopes=len(groups),latency=False,fields=["paired_reads","guest_file","expert_h2d"],workers=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("context","study","receipts"):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(report(a.context,a.study,ledger(a.receipts)),sort_keys=True))
