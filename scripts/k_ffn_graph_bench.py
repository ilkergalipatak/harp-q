"""One bounded client and exactly one real Mistral block, not a whole-model timing."""
import argparse
import ctypes as C
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter_ns as ns

import numpy as np
from harpq.k_attest import attested_reader
from harpq.k_rows import RowDot
from harpq.lazy_experts import bound_bytes
from k_ffn_probe import KEYS
from screen_k_attest import inputs, MANIFEST, TABLE, need, sha256_file

PINS = {"r1-own": "3fe11549f236e064129b0883355fd7b1fefc6c953697db4cb6accd3257087aa8",
        "r3-common": "249a9543bbceacccdb63804b5ebe0844633b13b6f84630a72e25f6ca86942acf"}
ROWS = "d129131aed80f896c12a391c38402f0f968c9024e337826164bdd640b6ec2633"
MODES = ("split", "ready", "demand", "reread")


class Admission:
    def __init__(self, mode, load):
        if mode not in MODES:
            raise ValueError("unknown admission")
        self.mode, self.load = mode, load
        self.cache = {i:load(i) for i in range(3)} if mode in ("split","ready") else {}

    def take(self, i):
        if i in self.cache:
            return self.cache[i]
        w = self.load(i)
        if self.mode == "demand":
            self.cache[i] = w
        return w


class Graph:
    def __init__(self, lib):
        self.lib, self.plans = C.CDLL(str(lib)), {}
        ptr, num = C.c_void_p, C.c_int
        self.lib.hq_ffn_plan.argtypes = [num]*3
        self.lib.hq_ffn_plan.restype = ptr
        self.lib.hq_ffn_eval.argtypes = [ptr]*3+[C.c_size_t,ptr]
        self.lib.hq_ffn_eval.restype = num
        self.lib.hq_ffn_free.argtypes = [ptr]
        self.lib.hq_ffn_free.restype = None

    def prepare(self, k, r, c):
        if (k,r,c) not in self.plans:
            handle = self.lib.hq_ffn_plan(k,r,c)
            if not handle:
                raise ValueError("invalid native CPU graph")
            self.plans[k,r,c] = handle
        return self.plans[k,r,c]

    def op(self, k, rows, x, data):
        if (x.ndim!=1 or x.dtype!=np.float32 or not x.flags.c_contiguous or
                not data.flags.c_contiguous or data.dtype!=(np.float32 if k==0 else np.uint8)):
            raise ValueError("incorrect graph input")
        handle = self.prepare(k,rows,len(x))
        y = np.empty(rows,"f")
        if self.lib.hq_ffn_eval(handle,x.ctypes.data,data.ctypes.data,data.nbytes,y.ctypes.data):
            raise ValueError("invalid admitted rows or failed graph")
        return y

    def close(self):
        for handle in self.plans.values():
            self.lib.hq_ffn_free(handle)
        self.plans.clear()


def read_bytes():
    return int(dict(s.split(":") for s in Path("/proc/self/io").read_text().splitlines())["read_bytes"])


def run(a):
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    mem = lambda key: int((group/key).read_text())
    need(group.name.endswith(".scope") and mem("memory.max")==4<<30 and mem("memory.swap.max")==0,
         "unlimited host")
    pin = PINS[a.history]
    with np.load(BytesIO(bound_bytes(a.oracle,pin,2<<20)),allow_pickle=False) as archive:
        oracle = {k:archive[k] for k in archive}
    index,crc = inputs(a.packs,a.crc)
    need(sha256_file(a.rows)==ROWS and sha256_file(a.graph)==a.graph_pin,"unexpected native library")
    native = RowDot(a.rows)
    graph = Graph(a.graph)
    for key in KEYS:
        m = index[key]; graph.prepare(int(m["kind"][1]),*m["shape"])
    graph.prepare(0,14336,14336)
    events, steps, sample = [], [], []
    with attested_reader(a.table,TABLE,MANIFEST)(a.packs,index,checksum=crc) as reader:
        def load(i):
            key=KEYS[i]; m=index[key]; start=ns()
            parts,b=reader.load(key,len(m["size"])); checked=ns()
            need(b==sum(m["size"]) and len(parts)==len(m["size"]),"incomplete admitted stage")
            w=parts if a.mode=="split" else native.pack(m["kind"],parts,*m["shape"])
            events.append([i,b,checked-start,ns()-checked])
            return w
        begin=ns(); setup_io=read_bytes()
        admit=Admission(a.mode,load)
        initial=dict(ns=ns()-begin,io=read_bytes()-setup_io,loads=events.copy())
        for i,x in enumerate(oracle["x"]):
            count=len(events); io0=read_bytes(); times=[]
            def dot(j,v):
                m=index[KEYS[j]]; w=admit.take(j); start=ns()
                y=(native(m["kind"],w,*m["shape"],v,"q8x2") if a.mode=="split" else
                   graph.op(int(m["kind"][1]),m["shape"][0],v,w.raw))
                times.append(ns()-start)
                return y
            begin=ns()
            gate=dot(0,x); up=dot(1,x)
            start=ns(); product=graph.op(0,len(up),gate,up); activation=ns()-start
            y=dot(2,product)
            elapsed=ns()-begin; io=read_bytes()-io0
            data=dict(gate=gate,up=up,product=product,y=y)
            # Output checking, including intermediate arrays, is outside the measured interval.
            errors={k:float(np.max(np.abs(v-oracle[k][i]))) for k,v in data.items()}
            passed=all(np.allclose(v,oracle[k][i],rtol=.002,atol=.002) for k,v in data.items())
            steps.append(dict(ns=elapsed,io=io,loads=events[count:],dots=times,activation=activation,
                              errors=errors,passed=bool(passed),sha={k:sha256(v).hexdigest() for k,v in data.items()}))
            sample.append(data)
        auth=reader.auth_receipt()
    graph.close()
    if a.save is not None:
        with a.save.open("xb") as f:
            np.savez(f,**{k:np.stack([d[k] for d in sample]) for k in sample[0]})
    need(mem("memory.peak")<=4<<30 and mem("memory.swap.current")==0,"scope overflow")
    return dict(mode=a.mode,history=a.history,oracle=pin,manifest=MANIFEST,rows=ROWS,graph=a.graph_pin,
                initial=initial,steps=steps,auth=auth,scope=group.name,peak=mem("memory.peak"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("packs","crc","rows","graph","table","oracle"):
        p.add_argument(k,type=Path)
    p.add_argument("graph_pin");p.add_argument("history",choices=PINS);p.add_argument("mode",choices=MODES)
    p.add_argument("--save",type=Path)
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
