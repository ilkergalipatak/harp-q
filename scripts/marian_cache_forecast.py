"""Replay actual uncached WMT band *requests*, never label forecasts as reads."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from audit_marian_bands import GPU, SEAL, read, require
from harpq.marian_band_cache import CAPS, CODE, LAYERS, sources, traffic

PANEL="b52fec53912fe62679f35e9f5db55cfa3aaf20a28edd33cf948ebb2830630842"
PINS={"stream":"3b53f8c7bf6dba3e0ff9de373ecc738056e0cd29d08ed1339d45742e364f2cfb",
      "teacher-stream":"eef79fb5042177e4b4dac9c26f71d4c53f0d6a8fc8b1bbf75947e5383399e2e1"}
STEPS={"stream":17464,"teacher-stream":18215}

def rows(root,arm):
    m=read(root/arm/"manifest.json",PINS[arm])
    require((m["arm"],m["gpu"],m["core"],m["panel"],m["streamed"],m["teacher"])
            ==(arm,GPU,SEAL,PANEL,True,arm=="teacher-stream"),"wrong physical reference")
    seen=set(); steps=0
    for n,digest in zip(range(16,257,16),m["parts"],strict=True):
        part=read(root/arm/f"part-{n:03}.json",digest)
        require(len(part)==16,"incomplete sentence block")
        for r in part:
            bands=bytes.fromhex(r["bands"]); length=len(r["ids"])
            require(r["id"] not in seen and length>0 and len(bands)==6*length and max(bands)<8
                    and r["file_h2d"]==[length*245760,length*196608],"invalid source witness")
            seen.add(r["id"]); steps+=length
            yield r,bands
    require(len(seen)==256 and steps==STEPS[arm],"truncated physical baseline")

def forecast(root,arm):
    counts={k:Counter() for k in CAPS}; hashes={k:sha256() for k in CAPS}
    for _,bands in rows(root,arm):
        for k,(g,h) in CAPS.items():
            e=sources(bands,g,h); counts[k].update(traffic(e))
            hashes[k].update(len(e).to_bytes(4,"little"));hashes[k].update(e)
    cells={}; base=counts["zero"]
    for k,(g,h) in CAPS.items():
        totals=dict(counts[k])
        cells[k]=dict(**totals,events_sha=hashes[k].hexdigest(),
                      retained_gpu_host_bytes=[g*CODE*LAYERS,h*CODE*LAYERS])
        if k!="zero":
            cells[k]["forecast_pass"]=all(10*totals[t]<=9*base[t] for t in ("file","h2d"))
    return dict(source_manifest=PINS[arm],panel=PANEL,sentences=256,steps=STEPS[arm],cells=cells)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path)
    a=p.parse_args()
    print(json.dumps(dict(forecast_only=True,arms={k:forecast(a.archive,k) for k in PINS}),sort_keys=True))
