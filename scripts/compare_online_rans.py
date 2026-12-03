"""Paired timings on the complete paid group path, with only the native symbol changed."""
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
from hashlib import sha256

from price_anchor_parent import Rans
from profile_online_groups import Bank,base,measured,t


def run():
    cg=base.cgroup(4);idle=base.check_idle(base.GPU);base.verify_cuda_mask(base.GPU)
    t.cuda.set_per_process_memory_fraction((4<<30)/t.cuda.get_device_properties(0).total_memory)
    t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
    out=Path(os.environ["OUT"])
    raw=(out/"profile-samples.json").read_bytes()
    assert sha256(raw).hexdigest()=="e1f6f096e5a7a8b639afb5121bef4868ee89a30df3a39a2f09ea31f8c340b826"
    pins={int(k):v for k,v in json.loads(raw)["pins"].items()}
    ids=[k for i in range(32) for k in sorted(range(i*14,i*14+14),key=lambda k:sha256(f"profile-v1:{k}".encode()).digest())[:2]]
    assert len(ids)==64 and set(ids)==pins.keys()
    b=Bank("split");b.start(0);b.j=4
    codec={k:Rans(out/"rans-pair.so") for k in ("old","lookup")}
    lib=codec["lookup"].lib
    lib.hq_anchor_dec_lut.argtypes=lib.hq_anchor_dec.argtypes
    lib.hq_anchor_dec_lut.restype=lib.hq_anchor_dec.restype
    lib.hq_anchor_dec=lib.hq_anchor_dec_lut
    for i in (0,1):
        k=next(j for j in range(i*14,i*14+14) if j not in pins)
        hashes=[]
        for variant in codec.values():b.codec=variant;hashes.append(measured(b,k)[0])
        assert hashes[0]==hashes[1]
    counts=defaultdict(Counter);rows={};matched=0
    for run_id,seq in enumerate((ids,list(reversed(ids)))):
        for k in seq:
            arms=list(codec)
            if (ids.index(k)+run_id)%2:arms.reverse()
            label=f"{run_id}/{'odd' if k//14%2 else 'even'}"
            pair={}
            for arm in arms:
                b.codec=codec[arm]
                pin,ns=measured(b,k);assert pin==pins[k]
                total=sum(ns.values());pair[arm]=[total,ns["rans_wrapper"]]
                counts[label][arm]+=total;counts[label][arm+"_wrapper"]+=ns["rans_wrapper"]
                matched+=1
            rows[f"{run_id}/{k}"]=dict(order=arms,ns=pair)
    b.close();assert matched==256
    base.write_json(out/"rans-samples.json",rows)
    ratios={k:dict(total=v["lookup"]/v["old"],wrapper=v["lookup_wrapper"]/v["old_wrapper"],
                   other=(v["lookup"]-v["lookup_wrapper"])/(v["old"]-v["old_wrapper"])) for k,v in counts.items()}
    return dict(ns=counts,ratios=ratios,admit=all(v["total"]<.90 for v in ratios.values()),matched=matched,
                sample=base.digest(out/"rans-samples.json"),gpu=base.GPU,idle=idle,host=int((cg/"memory.peak").read_text()),
                gpu_reserved=t.cuda.max_memory_reserved(),events=(cg/"memory.events").read_text())


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks required")
    with base.gpu_lock(base.GPU),t.inference_mode():print(json.dumps(run(),sort_keys=True,allow_nan=False))
