"""Run the identical ten-step worker with only its native entropy decode symbol changed."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from unittest.mock import patch

from price_online_lease import checked

DRAW="1b85fd60dcdd16bf61e7e56ff35861ff2e08e337ef9ec40cfb2b51a0df1bbe82"
LIB="f3f931fbde368e40f748a5c541414f4f003e74e2aa03086d4159fa07d8f56a29"
STUDY="ed633c9ef6505638e4dab80e38ab7077cc83b9fc2f845fa128cade5f34e06bb2"
OUT=Path(os.environ["OUT"]);PREV=OUT.parent


def record(path,value):
    with path.open("x") as f: print(json.dumps(value,sort_keys=True,allow_nan=False),file=f)


def worker(arm):
    import run_online_lease as live
    import run_middle_seekable as seek
    import serve_middle_bank as split
    from price_anchor_parent import Rans
    library=PREV/"rans-pair.so"
    assert sha256(library.read_bytes()).hexdigest()==LIB
    def lookup(unused_path):
        r=Rans(library);lib=r.lib
        lib.hq_anchor_dec_lut.argtypes=lib.hq_anchor_dec.argtypes;lib.hq_anchor_dec_lut.restype=lib.hq_anchor_dec.restype
        lib.hq_anchor_dec=lib.hq_anchor_dec_lut
        return r
    with live.original.gpu_lock(live.original.GPU),live.t.inference_mode(),patch.object(split,"Rans",lookup),patch.object(seek,"Rans",lookup):
        live.run(arm)


def run():
    draw=checked(PREV/"draw.json",DRAW)
    assert checked(PREV/"rans-report.json",STUDY)["admit"] is True
    order=list(reversed(draw["order"]))
    for arm in order:
        cmd=["systemd-run","--user","--scope","--quiet","-p","MemoryMax=4G","-p","MemorySwapMax=0",
             "--",sys.executable,"-u",__file__,"worker",arm]
        with (OUT/f"{arm}.log").open("x") as log,(OUT/f"{arm}.err").open("x") as err:
            with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1) as p:
                for j,cap in enumerate(draw["grants"]):
                    ready=p.stdout.readline().strip()
                    if ready!=f"READY {j}":raise RuntimeError(f"missing READY {arm}/{j}: {ready!r}")
                    print(ready,file=log,flush=True);p.stdin.write(f"{cap}\n");p.stdin.flush()
                    done=p.stdout.readline().strip()
                    if not done.startswith(f"DONE {j} {cap} "):raise RuntimeError(f"missing DONE {arm}/{j}: {done!r}")
                    print(done,file=log,flush=True)
                p.stdin.close()
                if p.wait():raise RuntimeError(f"{arm} worker failed")
    record(OUT/"pins.json",{arm:sha256((OUT/f"live-{arm}.json").read_bytes()).hexdigest() for arm in order})


def audit():
    draw=checked(PREV/"draw.json",DRAW);pins=json.loads((OUT/"pins.json").read_bytes());result={}
    assert set(pins)==set(draw["order"])=={"split","seekable"}
    for arm in pins:
        new=checked(OUT/f"live-{arm}.json",pins[arm]);old=checked(PREV/f"live-{arm}.json",draw["receipts"][arm])
        assert all(new[k]==old[k] for k in ("arm","gpu","input","row","trace","opened","startup"))
        assert sha256((OUT/f"trace-{arm}.json").read_bytes()).hexdigest()==old["trace"]
        assert new["scope"]!=old["scope"] and 0<new["host"]<=4<<30 and 0<new["gpu_peak"]<=4<<30
        ev=dict(l.split() for l in new["events"].splitlines());assert ev["oom"]==ev["oom_kill"]=="0"
        a=[];b=[];whole=guest=0
        for cap,x,y in zip(draw["grants"],new["steps"],old["steps"],strict=True):
            assert x["cap"]==cap and all(x[k]==y[k] for k in ("j","cap","held","common","gate","scores","kv","loss"))
            assert all(x["admission"][k]==y["admission"][k] for k in ("kept","evict","fill","released"))
            assert x["ns"]>0 and x["guest"]>=x["gate"]+x["common"]
            a.append(x["ns"]);b.append(y["ns"]);whole+=x["gate"]+x["common"];guest+=x["guest"]
        assert len(a)==10
        result[arm]=dict(whole=whole,guest=guest,prefill_s=a[0]/1e9,decode_s=[v/1e9 for v in a[1:]],
                         median_s=median(a[1:])/1e9,sum_s=sum(a[1:])/1e9,
                         sum_ratio=sum(a[1:])/sum(b[1:]),median_ratio=median(a[1:])/median(b[1:]),
                         wins=sum(x<y for x,y in zip(a[1:],b[1:])),host=new["host"],gpu_reserved=new["gpu_peak"])
    return dict(arms=result,matched=20,trace_identities=2,order=list(reversed(draw["order"])),
                admitted=all(r["sum_ratio"]<.90 and r["median_ratio"]<1 for r in result.values()))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    if sys.argv[1]=="worker":worker(sys.argv[2])
    elif sys.argv[1]=="run":run()
    elif sys.argv[1]=="audit":print(json.dumps(audit(),sort_keys=True,allow_nan=False))
    else:raise ValueError("unknown action")
