"""Isolated host component, not a decoder: same 80 authenticated weights, controlled surrogate inputs."""
import argparse,json,os
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from harpq.integrity import sha256_file
from harpq.k_anchor import WIDTH
from harpq.k_ram_probe import order,qualify,scanner
from harpq.k_resident import StageReader
from harpq.k_rows import RowDot
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum

MANIFEST="046f0355f5fc84ffbdc0cc7ce8c21fa39d60f7fa8471034b618390a62046432b"
PARENT="3c0b08ee7adca3622cd5055d8a5b203837732f8f3b6bdfd7081c18fd91fdde88"
OLD="d129131aed80f896c12a391c38402f0f968c9024e337826164bdd640b6ec2633"


def run(a):
    prev=json.loads(bound_bytes(a.study/"audit.json",PARENT,1<<20));tag="i0-g4-r1-own-base"
    ref=json.loads(bound_bytes(a.study/"out"/tag/"packet/run.json",prev["cases"][tag]["run"],1<<20))
    names=[v[0] for v in ref["steps"][1]["scope"]["transfer"]["host"]]
    if len(set(names))!=80 or len(names)!=80 or sha256_file(a.rows)!=OLD:raise ValueError("incorrect RAM fixture")
    group=Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    take=lambda k:(group/k).read_text().strip()
    if not group.name.endswith(".scope") or int(take("memory.max"))!=4<<30 or take("memory.swap.max")!="0":raise ValueError("unlimited host")
    ix=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["index"]
    read=StageReader(a.packs,{n:ix[n] for n in names},checksum=native_checksum(a.crc))
    op={8:RowDot(a.dot8),16:RowDot(a.dot16)};old=RowDot(a.rows);scan=scanner(a.scan)
    rng=np.random.default_rng(530117);specs=[];xor=[];expected=[];read_bytes=0
    for n in names:
        m=ix[n];kind=m["kind"];r,c=m["shape"];parts,b=read.load(n,len(WIDTH[kind]))
        w=old.pack(kind,parts,r,c);read_bytes+=b;del parts
        x=rng.standard_normal(c,dtype="f");specs.append((kind,w,r,c,x))
        xor.append(int(np.bitwise_xor.reduce(w.raw.reshape(-1).view("<u8"))))
        expected.append(sha256(old(kind,w,r,c,x,"q8x2")).hexdigest())
    del read
    def sweep(mode):
        count=16 if mode.endswith("16") else 8
        start=perf_counter_ns()
        if mode.startswith("read"):out=[scan(w.raw,count)[0] for _,w,_,_,_ in specs]
        else:out=[op[count](*s,"q8x2") for s in specs]
        ns=perf_counter_ns()-start
        ok=(out==xor if mode.startswith("read") else [sha256(x).hexdigest() for x in out]==expected)
        if not ok:raise ValueError("changed data/checksum/output")
        return ns
    def io():return int(dict(v.split(":") for v in Path("/proc/self/io").read_text().splitlines())["read_bytes"])
    for mode in order()[0]:sweep(mode)
    samples=[];start=io()
    for seq in order():samples.append({m:sweep(m) for m in seq})
    if io()!=start or int(take("memory.peak"))>4<<30 or take("memory.swap.current")!="0":
        raise ValueError("nonresident replay or host overflow")
    times={k:[v[k]/1e6 for v in samples] for k in samples[0]}
    return dict(parent=PARENT,reference=prev["cases"][tag]["run"],names=names,seed=530117,
        files=read_bytes,payload=sum(w.nbytes for _,w,_,_,_ in specs),hashes=expected,xor=xor,
        libs=[sha256_file(p) for p in (a.rows,a.dot8,a.dot16,a.scan,a.crc)],scope=group.name,
        peak=int(take("memory.peak")),events=take("memory.events"),cpus=sorted(os.sched_getaffinity(0)),
        order=order(),ns=samples,ms={k:[float(np.mean(v)),float(np.median(v)),float(np.quantile(v,.95))] for k,v in times.items()},
        passed=qualify(times["dot8"],times["dot16"]),warm_read=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("study","packs","crc","rows","dot8","dot16","scan"):p.add_argument(name,type=Path)
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
