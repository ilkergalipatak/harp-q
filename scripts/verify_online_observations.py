"""Recompute published component ratios and verify the actual READY/DONE transcript."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys


def read(path,pin=None):
    raw=path.read_bytes()
    if pin is not None and sha256(raw).hexdigest()!=pin:raise ValueError(f"changed {path.name}")
    return json.loads(raw)


def check_transcript(out,arm,worker_pin):
    receipt=read(out/f"live-{arm}.json",worker_pin)
    expected=[]
    for i,s in enumerate(receipt["steps"]):
        assert s["j"]==i and s["ns"]>0
        expected.extend((f"READY {i}",f'DONE {i} {s["cap"]} {s["ns"]}'))
    assert (out/f"{arm}.log").read_text().splitlines()==expected
    return len(receipt["steps"])


def verify(out):
    draw=read(out/"draw.json","1b85fd60dcdd16bf61e7e56ff35861ff2e08e337ef9ec40cfb2b51a0df1bbe82")
    transcript=sum(check_transcript(out,k,pin) for k,pin in draw["receipts"].items())
    profile=read(out/"profile.json");samples=read(out/"profile-samples.json",profile["samples"])
    lut=read(out/"rans-report.json","ed633c9ef6505638e4dab80e38ab7077cc83b9fc2f845fa128cade5f34e06bb2")
    pairs=read(out/"rans-samples.json",lut["sample"])
    ids=[k for i in range(32) for k in sorted(range(14*i,14*i+14),
         key=lambda j:sha256(f"profile-v1:{j}".encode()).digest())[:2]]
    assert set(map(int,samples["pins"]))==set(ids) and all(len(h)==64 for h in samples["pins"].values())
    assert len(samples["rows"])==len(pairs)==128
    sums=defaultdict(Counter);timings=defaultdict(Counter)
    for i,k in enumerate(ids):
        parity="odd" if k//14%2 else "even"
        for r,order in enumerate(("forward","reverse")):
            ns=samples["rows"][f"{order}/{k}"]
            assert all(type(v) is int and v>=0 for v in ns.values())
            sums[f"{order}-{parity}"].update(ns)
            row=pairs[f"{r}/{k}"];arms=["old","lookup"]
            assert row["order"]==(arms[::-1] if (i+r)%2 else arms)
            for arm in arms:
                total,wrapper=row["ns"][arm];assert 0<wrapper<total
                timings[f"{r}/{parity}"][arm]+=total
                timings[f"{r}/{parity}"][arm+"_wrapper"]+=wrapper
    assert sums==profile["ns"] and timings==lut["ns"]
    shares=[v["rans_wrapper"]/sum(v.values()) for v in sums.values()]
    ratios=[v["lookup"]/v["old"] for v in timings.values()]
    assert min(shares)>.5 and max(ratios)<.9 and lut["matched"]==256 and profile["completed"]==128
    return dict(transcript_steps=transcript,profile_groups=len(ids),strata=len(ratios),
                host_entropy_share=[min(shares),max(shares)],group_time_ratio=[min(ratios),max(ratios)])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks required")
    print(json.dumps(verify(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
