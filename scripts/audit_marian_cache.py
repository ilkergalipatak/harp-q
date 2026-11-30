"""Validate every greedy output, selected band, physical range and transfer outside the worker."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from audit_marian_bands import GPU, SEAL, read, require
from harpq.marian_band_cache import CAPS, CODE, FRAME_PAIR, FILE, GPU as GPU_HIT, receipt, sources, traffic
from marian_cache_forecast import PANEL, PINS, STEPS, forecast, rows


def verify_sentence(orig,got,bands,cell,teacher):
    for k in ("id","ids","bands","capped"):
        require(orig[k]==got[k],"changed "+k)
    if teacher:
        old=np.asarray(orig["loss"],dtype="<f8");new=np.asarray(got["loss"],dtype="<f8")
        require(old.shape==new.shape==(len(orig["ids"]),) and np.isfinite(new).all()
                and old.tobytes()==new.tobytes(),"changed teacher losses")
    src=sources(bands,*CAPS[cell])
    expected=receipt(bands,([s,b*FRAME_PAIR if s==FILE else -1,FRAME_PAIR if s==FILE else 0,
                             0 if s==GPU_HIT else CODE] for b,s in zip(bands,src,strict=True)))
    require(all(got[k]==v for k,v in expected.items()),"wrong source, range or copies")
    return src


def run(original,root,forecast_pin,ledger):
    f=read(root/"forecast.json",forecast_pin)
    require(f==dict(forecast_only=True,arms={a:forecast(original,a) for a in PINS}),"changed forecast")
    entries=[line.split() for line in ledger.read_text().splitlines()]
    pins=dict((p,h) for h,p in entries)
    require(len(entries)==len(pins)==4 and set(pins)=={f"{c}/{a}/manifest.json"
            for c in ("narrow","wide") for a in PINS},"wrong or duplicate worker ledger")
    out={};groups=set()
    for cell in ("narrow","wide"):
        for arm,teacher in (("stream",False),("teacher-stream",True)):
            key=f"{cell}/{arm}";d=root/key
            m=read(d/"manifest.json",pins[key+"/manifest.json"])
            base=read(original/arm/"manifest.json",PINS[arm])
            require(all(m[v]==base[v] for v in ("arm","panel","view","core","cal","gpu","torch","streamed","teacher"))
                    and (m["panel"],m["gpu"],m["core"],m["cache"])==(PANEL,GPU,SEAL,cell),"changed inputs or engine")
            require(m["host_cap"]==4<<30 and m["swap"]==0 and 0<m["peak"]<=4<<30 and m["torch_peak"]>0
                    and m["group"].startswith("run-") and m["group"] not in groups,"invalid worker scope")
            groups.add(m["group"]);events=dict(v.split() for v in m["events"].splitlines())
            require(events["oom"]==events["oom_kill"]=="0","worker OOM")
            def measured():
                for n,h in zip(range(16,257,16),m["parts"],strict=True):
                    part=read(d/f"part-{n:03}.json",h);require(len(part)==16,"incomplete part")
                    yield from part
            counts=Counter()
            for (r,b),z in zip(rows(original,arm),measured(),strict=True):
                counts.update(traffic(verify_sentence(r,z,b,cell,teacher)))
            target=f["arms"][arm]["cells"][cell]
            require(all(target[k]==v for k,v in counts.items()) and m["retained_gpu_host_bytes"]==
                    target["retained_gpu_host_bytes"],"forecast or residence mismatch")
            out[key]=dict(**counts,retained_gpu_host_bytes=m["retained_gpu_host_bytes"],steps=STEPS[arm],
                          sentences=256,host_peak=m["peak"],torch_peak=m["torch_peak"],traffic_pass=target["forecast_pass"])
    return dict(cells=out,scopes=len(groups),forecast=forecast_pin,physical=True,latency=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("original","archive"):p.add_argument(k,type=Path)
    p.add_argument("forecast_sha");p.add_argument("ledger",type=Path);a=p.parse_args()
    print(json.dumps(run(a.original,a.archive,a.forecast_sha,a.ledger),sort_keys=True))
