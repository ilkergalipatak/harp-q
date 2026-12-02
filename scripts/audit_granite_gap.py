"""Independent receipt, routing and history audit of two delayed expert refinements."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_granite_native_cache import scope
from audit_marian_bands import read, require
from granite_native_period import digest, feed_history
from run_granite_gap import freeze, panel, GPU
from harpq.granite_extent import check_ranges
from harpq.granite_rtn_wire import projection_bill
from harpq.mixtral_wsl import verify_admission


def route_counts(before, after):
    exact = np.all(before == after, axis=-1)
    members = np.all(np.sort(before, axis=-1) == np.sort(after, axis=-1), axis=-1)
    return dict(exact=int(exact.sum()), order_only=int((members & ~exact).sum()),
                membership=int((~members).sum()))


def first_diff(before, after):
    if len(before) != len(after):
        raise ValueError("unequal history lengths")
    return next((i for i,(a,b) in enumerate(zip(before,after)) if a!=b), None)


def common_prefix(intact, control, q):
    """A healthy matched control must rejoin intact up to its first different input."""
    end=first_diff(intact["inputs"][q],control["inputs"][q])
    require(all(np.array_equal(control[k][q,:end].view("u1"),intact[k][q,:end].view("u1"))
                for k in ("z","ids","tr")), "control differs on the common input prefix")


def arrays(d, n, r):
    for name, key in (("scores.bin","scores"),("routes.bin","routes"),("io.txt","io")):
        require(digest(d/name)==r[key], "unsealed "+name)
    z=np.memmap(d/"scores.bin","<f4",mode="r").reshape(n,32,49152)
    ids=np.fromfile(d/"routes.bin","<i4").reshape(n,32,24,8)
    tr=np.loadtxt(d/"io.txt",dtype=np.int64).reshape(n,32,24,2,8,8)
    return z,ids,tr


def intact_gate(study, old, pair=0):
    wave,start,_,prior_pin=panel(pair)
    archived=old/f"wide/w{wave}"
    prior=read(archived/"period.json", prior_pin)
    r=json.loads((study/"intact/period.json").read_bytes())
    require(r["rc"]==0 and r["gap_arm"]=="intact" and r["inputs"]==prior["inputs"][start:start+2] and
            r["prompt_sha"]==sha256(freeze(old,pair)).hexdigest(), "intact history")
    for new,previous in zip(arrays(study/"intact",2,r),arrays(archived,10,prior)):
        require(np.array_equal(new.view("u1"),previous[start:start+2].view("u1")), "intact differs from frozen worker")


def rows(text):
    return np.array([list(map(int,row.split())) for row in text],dtype=np.int64)


def worker(study, old, arm, slots, exe, pair=0):
    d=study/arm
    adm=json.loads((study/(arm+"-admission.json")).read_bytes())
    require(adm["gpu"]==GPU and adm["exe"]==exe, "wrong GPU/worker")
    verify_admission(GPU,adm["idle"])
    r=json.loads((d/"period.json").read_bytes())
    log,peak,_=scope(d,r,slots,1,exe)
    require(r["layout"]=="extents" and r["positions"]==32, "wrong layout or context")
    z,ids,tr=arrays(d,2,r)
    ordered=np.sort(ids,axis=-1)
    require(np.isfinite(z).all() and ordered.min()>=0 and ordered.max()<32 and
            (np.diff(ordered,axis=-1)>0).all(), "nonfinite or invalid routes")
    prompt=freeze(old,pair)
    history=("\n".join(r["inputs"])+"\n").encode()
    require(sha256(history).hexdigest()==r["history_sha"] and
            np.array_equal(rows(r["inputs"])[:,:16],rows(prompt.splitlines())), "unsealed inputs")
    if arm.startswith("matched-"):
        require("input_mode" not in r and "gap_arm" not in r and not any(x.startswith("GNFEED ") for x in log),
                "matched control must consume explicit IDs intact")
    else:
        fed,choices=feed_history(prompt,log,32,49152)
        require(r["gap_arm"]==arm and r["input_mode"]=="prompt-only-native" and
                r["prompt_sha"]==sha256(prompt).hexdigest() and fed==history and
                np.array_equal(z.argmax(-1),choices), "invalid self-fed history")
    def events(tag,n):
        return np.array([list(map(int,x.split()[1:])) for x in log if x.startswith(tag+" ")]).reshape(2,32,n)
    cache=events("GNCACHE",6);ranges=events("GNRANGE",7)
    table=np.frombuffer(slots,"u1").reshape(24,32)
    target={"early":0,"late":23}.get(arm,-1)
    layers=np.arange(24)[:,None]
    for q in range(2):
        resident=np.zeros_like(table)
        for t in range(32):
            seq=ids[q,t];sel=ordered[q,t]
            depth=3+((sel==seq[:,:1])|(sel==seq[:,1:2])).astype(int)
            if target>=0 and t in (17,18):
                depth[target]=3
            for p in (0,1):
                a=tr[q,t,:,p]
                require(np.all(a[...,0]==layers) and np.array_equal(a[...,1],sel) and np.all(a[...,2]==p)
                        and np.array_equal(a[...,3],depth) and np.array_equal(a[...,4],depth) and
                        np.array_equal(a[...,7],resident[layers,sel]), "route, requested/applied prefix or tier")
            resident[layers,sel]=table[layers,sel]
            per_slot=sum(projection_bill(part,3)[1] for part in ("input","output"))
            s=cache[q,t]; rg=ranges[q,t]
            require(s[:2].tolist()==[q,t] and rg[:3].tolist()==[q,t,1] and s[2]>=rg[5] and s[5]>0 and
                    s[3:5].tolist()==[int((resident==tier).sum())*per_slot for tier in (1,2)],"cache/range event")
            check_ranges(tr[q,t].reshape(384,8),"extents",rg[3:])
    guest=[int(x.split()[1]) for x in log if x.startswith("GNREAD ")]
    require(len(guest)==1 and guest[0]>=int(cache[...,2].sum()),"missing guest read counter")
    return dict(z=z,ids=ids,tr=tr,inputs=rows(r["inputs"]),bill=tr[...,5:7].sum(axis=(2,3,4)),
                guest=cache[...,2],peak=peak,host_peak=r["peak"],period=digest(d/"period.json"),
                group=r["group"],time=r["interval_ns"],boot=adm["boot"],supervisor=adm["supervisor"])


def compare(arm, control, q):
    a,b=arm["z"][q],control["z"][q]
    diff=a.astype(np.float64)-b
    refs=control["ids"][q]
    ids=arm["ids"][q]
    return dict(first_prediction_diff=first_diff(a.argmax(-1),b.argmax(-1)),
                first_consumed_diff=first_diff(arm["inputs"][q],control["inputs"][q]),
                changed_scores=(a.view("u4")!=b.view("u4")).sum(axis=-1).tolist(),
                rms=np.sqrt(np.mean(diff**2,axis=-1)).tolist(),max_abs=np.abs(diff).max(axis=-1).tolist(),
                changed_predictions=np.flatnonzero(a.argmax(-1)!=b.argmax(-1)).tolist(),
                routes=[route_counts(x,y) for x,y in zip(refs,ids)],
                delta_expert_file_h2d=(arm["bill"][q]-control["bill"][q]).tolist(),
                delta_guest_read_bytes=(arm["guest"][q]-control["guest"][q]).tolist())


def audit(study, old, slots_path, exe, pair=0):
    _,start,_,prior_pin=panel(pair)
    intact_gate(study,old,pair)
    slots=slots_path.read_bytes()
    require(sha256(slots).hexdigest()=="a9d97b6d478887148fd49f6c279df4dd9cd2b216b4c4e972680b0f427a39e7ae",
            "wrong wide placement")
    workers={arm:worker(study,old,arm,slots,exe,pair) for arm in ("intact","early","late")}
    intact=workers["intact"]
    reports={}
    for arm,layer in (("early",0),("late",23)):
        w=workers[arm]
        for key in ("z","ids","tr","inputs"):
            require(np.array_equal(w[key][:,:17].view("u1"),intact[key][:,:17].view("u1")),
                    "differs before intervention")
        control=intact
        if not np.array_equal(w["inputs"],intact["inputs"]):
            name="matched-"+arm
            control=workers[name]=worker(study,old,name,slots,exe,pair)
        require(np.array_equal(w["inputs"],control["inputs"]), "no exact same-input reference")
        for q in range(2):
            common_prefix(intact,control,q)
        cases=[]
        for q in range(2):
            raw=w["tr"][q,17:19,layer]
            suffix=np.array([np.subtract(projection_bill(part,4),projection_bill(part,3))
                             for part in ("input","output")])
            # All cache tiers hold at most W6. The difference is tier-independent.
            local=4*suffix.sum(axis=0)
            require(np.all(raw[...,3:5]==3) and local.tolist()==[1835008,1572864], "local W6 suffix cost")
            cases.append(dict(local_suffix_not_requested=local.tolist(),
                              free=compare(w,intact,q),same_inputs=compare(w,control,q)))
        reports[arm]=cases
    values=list(workers.values())
    times=sorted(v["time"] for v in values)
    require(len(set(v["group"] for v in values))==len(values) and len({v["boot"] for v in values})==1
            and len({v["supervisor"] for v in values})==1
            and all(0<a<b for a,b in times) and all(x[1]<=y[0] for x,y in zip(times,times[1:])),
            "reused or overlapping scopes, reboot, or supervisor change")
    return dict(schema="granite-live-gap-1",exe=exe,reference=prior_pin,old_rows=[start,start+1],
                workers={k:{**{key:w[key] for key in ("period","host_peak","peak")},
                            "expert_file_h2d":w["bill"].sum(axis=1).tolist(),
                            "guest_read_bytes":w["guest"].sum(axis=1).tolist()} for k,w in workers.items()},
                comparisons=reports)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("study","old","slots"):p.add_argument(key,type=Path)
    p.add_argument("exe_sha")
    p.add_argument("--pair",type=int,choices=range(8),default=0)
    args=p.parse_args()
    print(json.dumps(audit(args.study,args.old,args.slots,args.exe_sha,args.pair),sort_keys=True,allow_nan=False))
