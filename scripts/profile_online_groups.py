"""Decompose the unchanged compressed split reader on preselected complete groups."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns

import run_middle_physical as base
from gate_wire import ZERO,checked,decode_mid,decode_parent,open_frame
from serve_middle_bank import Bank,device,expand,t


def group_hash(y):
    return sha256(y.contiguous().cpu().numpy()).hexdigest()


class Meter:
    def __init__(self,codec):
        self.codec=codec;self.times=Counter()

    def call(self,name,fn,*args,sync=False):
        start=perf_counter_ns()
        value=fn(*args)
        if sync:t.cuda.synchronize()
        self.times[name]+=perf_counter_ns()-start
        return value

    def decode(self,ctx,body):
        return self.call("rans_wrapper",self.codec.decode,ctx,body)


def measured(b,k):
    m=Meter(b.codec);dep=ZERO;p=mid=tail=None
    dev=[]
    t.cuda.synchronize();start=perf_counter_ns()
    for s in range(2 if k//14%2 else 3):
        off,n,pin=b.index[k,s]
        wire=m.call("pread_copy",b.io,k,s,off,n)
        def authenticate():
            assert sha256(wire).digest()==pin
            payload,length,raw_id=open_frame(k,s,wire,dep)
            assert raw_id.hex()==b.rows[k]["raw"][s]
            return payload,length,raw_id
        payload,length,raw_id=m.call("wire_check",authenticate)
        if s==0:p=m.call("host_decode",decode_parent,payload,m);raw=p
        elif s==1:mid=m.call("host_decode",decode_mid,payload,p,m);raw=mid
        else:
            def terminal():
                assert payload[:1]==bytes(1)
                return payload[1:]
            tail=m.call("host_decode",terminal);raw=tail
        m.call("raw_check",checked,raw,length,raw_id)
        dev.append(m.call("upload",device,raw,sync=True))
        dep=pin
    i=k//14
    y=m.call("gpu_expand",expand,dev[0],b.mu[i],b.flags[i],*dev[1:],sync=True)
    total=perf_counter_ns()-start
    m.times["host_other"]=m.times.pop("host_decode")-m.times["rans_wrapper"]
    m.times["other"]=total-sum(m.times.values())
    assert min(m.times.values())>=0
    return group_hash(y),m.times


def run():
    cg=base.cgroup(4);idle=base.check_idle(base.GPU);base.verify_cuda_mask(base.GPU)
    t.cuda.set_per_process_memory_fraction((4<<30)/t.cuda.get_device_properties(0).total_memory)
    t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
    b=Bank("split");b.start(0);b.j=4
    ids=[k for i in range(32) for k in sorted(range(14*i,14*i+14),key=lambda j:sha256(f"profile-v1:{j}".encode()).digest())[:2]]
    extra=[next(j for j in range(14*i,14*i+14) if j not in ids) for i in (0,1)]
    for k in extra:
        assert measured(b,k)[0]==group_hash(b.get(k))
    pins={k:group_hash(b.get(k)) for k in ids}
    sums=defaultdict(Counter);matched=0;details={}
    for order,seq in (("forward",ids),("reverse",reversed(ids))):
        for k in seq:
            pin,ns=measured(b,k);assert pin==pins[k]
            label=f"{order}-{'odd' if k//14%2 else 'even'}"
            sums[label].update(ns);matched+=1
            details[f"{order}/{k}"]=dict(ns)
    assert matched==128 and not b.cache
    b.close()
    share={k:{stage:n/sum(ns.values()) for stage,n in ns.items()} for k,ns in sums.items()}
    dominance=[s for s in sorted(set.intersection(*(set(v) for v in share.values()))) if all(v[s]>.5 for v in share.values())]
    out=Path(os.environ["OUT"])
    base.write_json(out/"profile-samples.json",dict(rows=details,pins=pins))
    return dict(ns=sums,shares=share,dominant=dominance,samples=base.digest(out/"profile-samples.json"),
                completed=matched,gpu=base.GPU,idle=idle,host_peak=int((cg/"memory.peak").read_text()),
                gpu_reserved=t.cuda.max_memory_reserved(),events=(cg/"memory.events").read_text())


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    with base.gpu_lock(base.GPU),t.inference_mode():print(json.dumps(run(),sort_keys=True,allow_nan=False))
