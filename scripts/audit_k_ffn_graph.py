"""Recompute block-only results on CPU from seven actual decode vectors and frozen scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from audit_k_tail import bounded, need, sha256_file
from k_ffn_graph_bench import KEYS, MANIFEST, MODES, PINS, ROWS
from launch_k_ffn_graph import design, GRAPH, PARENT


def counterfactual(gaps,external,host):
    """Conditional accounting, not predicted speed: every other elapsed interval stays fixed."""
    entries=list(zip(gaps,external,host,strict=True))
    need(entries and all(0<h<=g and c>0 for g,c,h in entries),"host calls outside warm interval")
    now,control,component=map(mean,zip(*entries))
    floor=now-component
    return dict(harp_ms=now,control_ms=control,component_ms=component,unchanged_floor_ms=floor,
                target_ms=.9*control,required_fraction=(now-.9*control)/component,
                possible=floor<=.9*control,intervals=len(entries))


def budget(previous,parent):
    series={k:[] for k in ("plain","primary","near","dot","whole_call")}
    for rep in range(2):
        for h in PINS:
            prefix=f"u{rep}-g4-{h}-"
            m=parent["cases"][prefix+"plain"]
            run=bounded(previous/"out"/(prefix+"plain")/"packet/run.json",m["run"])
            for role in ("plain","primary","near"):
                gaps=parent["cases"][prefix+role]["gaps"]
                need(len(gaps)==7,"control has incomplete token clock")
                series[role].extend(gaps)
            for s in run["steps"][1:]:
                calls=s["scope"]["transfer"]["host"]
                need(s["count"]==1 and len(calls)==len(set(c[0] for c in calls))==80 and
                     all(len(c)==6 and min(c[3:])>=0 for c in calls),"incomplete corrected host calls")
                series["dot"].append(sum(c[4] for c in calls)/1e6)
                series["whole_call"].append(sum(sum(c[3:]) for c in calls)/1e6)
    return {role:{k:counterfactual(series["plain"],series[role],series[k]) for k in ("dot","whole_call")}
            for role in ("primary","near")}


def check_sample(v,sizes):
    mode=v["mode"]; batch=list(enumerate(sizes))
    setup=mode in ("ready","split")
    want=[batch if setup else []]+[batch if mode=="reread" or (mode=="demand" and i==0) else [] for i in range(7)]
    excess=0
    for s,sequence in zip([v["initial"],*v["steps"]],want,strict=True):
        events=s["loads"]
        need([(j,b) for j,b,_,_ in events]==sequence and all(a>0 and p>0 for _,_,a,p in events),
             "noncausal admission or incorrect frame bytes")
        bill=sum(b for _,b in sequence)
        need(s["io"]>=bill and s["ns"]>0,"missing guest direct reads or clock")
        excess+=s["io"]-bill
    for s in v["steps"]:
        need(len(s["dots"])==3 and min(s["dots"])>0 and s["activation"]>0
             and sum(s["dots"])+s["activation"]<=s["ns"],"projection times exceed wall")
    k=7 if mode=="reread" else 1
    need((v["auth"]["mode"],v["auth"]["bytes"],v["auth"]["frames"])==("attested",sum(sizes)*k,7*k),
         "unverified frame admissions")
    return excess


def audit(root,previous,manifest):
    parent=bounded(previous/"audit.json",PARENT)
    index=bounded(manifest,MANIFEST)["index"]
    sizes=[sum(index[k]["size"]) for k in KEYS]
    raw={}; samples={}; scopes=set(); files={}
    for h,pin in PINS.items():
        cap=root/"out"/("capture-"+h)/"packet"; tag="u0-g4-"+h+"-plain"
        ref=bounded(previous/"out"/tag/"packet/run.json",parent["cases"][tag]["run"])
        need(sha256_file(cap/"block2.npz")==pin and sha256_file(cap/"scores.npy")==ref["scores"],"oracle changed")
        new=json.loads((cap/"run.json").read_bytes())
        need(new["stop"]==ref["stop"]=="horizon" and len(new["steps"])==len(ref["steps"])==8
             and new["seal"]==ref["seal"]==MANIFEST and new["slots"]==ref["slots"] and new["gpu"]==ref["gpu"]
             and all(new["slots"][k]=="ram" for k in KEYS),"wrong capture client")
        for s,t in zip(new["steps"],ref["steps"],strict=True):
            need(all(s[key]==t[key] for key in ("input","token","kv","traffic","sources","occupied","memory","count")),
                 "capture changed a full model result")
        with np.load(cap/"block2.npz",allow_pickle=False) as oracle:
            need(oracle["x"].shape==(7,4096) and np.isfinite(oracle["x"]).all(),"wrong hidden states")
            for m in ("ready","split"):
                p=root/"block-runs"/f"g0-{h}-{m}"/"sample.npz"
                with np.load(p,allow_pickle=False) as sample:
                    result=[]
                    for i in range(7):
                        labels=("gate","up","product","y")
                        need(set(sample)==set(labels),"incomplete FFN sample")
                        for k in labels:
                            expected=(7,4096 if k=="y" else 14336)
                            need(sample[k].shape==oracle[k].shape==expected and
                                 sample[k].dtype==oracle[k].dtype==np.float32,"wrong sampled output")
                        result.append(({k:sha256(sample[k][i]).hexdigest() for k in labels},
                                       {k:float(np.max(np.abs(sample[k][i]-oracle[k][i]))) for k in labels},
                                       all(np.allclose(sample[k][i],oracle[k][i],rtol=.002,atol=.002) for k in labels)))
                    samples[h,m]=result
    for tag,h,m in design():
        path=root/"block-runs"/tag/"raw.json"
        v=json.loads(path.read_bytes()); files[tag]=sha256_file(path)
        need((v["mode"],v["history"],v["manifest"],v["rows"],v["graph"],v["oracle"])==
             (m,h,MANIFEST,ROWS,GRAPH,PINS[h]) and 0<v["peak"]<=4<<30 and v["scope"] not in scopes,"wrong scope")
        scopes.add(v["scope"])
        excess=check_sample(v,sizes)
        for s,(digests,err,ok) in zip(v["steps"],samples[h,"split" if m=="split" else "ready"],strict=True):
            need(s["sha"]==digests and s["errors"]==err and s["passed"]==ok,"changed output or metric")
        steps=v["steps"]
        raw[tag]=dict(warm=mean(s["ns"] for s in steps[1:])/1e6,first=steps[0]["ns"]/1e6,
                      total=(v["initial"]["ns"]+sum(s["ns"] for s in steps))/1e6,
                      pack=sum(e[3] for s in [v["initial"],*steps] for e in s["loads"])/1e6,
                      setup=v["initial"]["ns"]/1e6,excess=excess,peak=v["peak"],
                      extra_warm_io=sum(s["io"]-sum(e[1] for e in s["loads"]) for s in steps[1:]))
    means={m:{key:mean(v[key] for k,v in raw.items() if k.endswith("-"+m)) for key in
              ("first","warm","total","pack","setup")} for m in MODES}
    groups=[{m:raw[f"g{i}-{h}-{m}"] for m in MODES} for i in range(4) for h in PINS]
    paired={m:[1-g[m]["warm"]/g["split"]["warm"] for g in groups] for m in ("ready","demand")}
    repaid=[g["demand"]["total"]<=g["split"]["total"] for g in groups]
    exact=all(ok for arr in samples.values() for _,_,ok in arr)
    return dict(parent=PARENT,files=files,cases=raw,means=means,paired=paired,repaid=repaid,parity=exact,
                conditional=budget(previous,parent),
                max_output_error=max(e["y"] for arr in samples.values() for _,e,_ in arr),
                max_boundary_error=max(max(e.values()) for arr in samples.values() for _,e,_ in arr),
                frame_bytes=sum(sizes),scopes=len(scopes),warm_extra=sum(v["extra_warm_io"] for v in raw.values()),
                guest_extra=sum(v["excess"] for v in raw.values()),
                advance=exact and all(min(a)>=.10 for a in paired.values()) and all(repaid))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("study","previous","manifest"):p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.study,a.previous,a.manifest),sort_keys=True,allow_nan=False))
