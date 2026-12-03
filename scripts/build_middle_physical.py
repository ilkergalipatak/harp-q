"""Materialize the prior byte census, bounded to four simultaneously encoded groups."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import shutil

import price_gate_wire as old
from gate_wire import encode
from physical_gate_index import make_index,parse_index

CENSUS="19c4033aa9f5cc26dfb065e00972014fc08e7ea3115210e2d9174c725689eab0"
PLAN="74dd715a90b38d03c70cf2e288520ab240a900fb59e05438b8e39465ad67b54c"
FRONT="a27c66343483f89bb53d97be8b4ad0dbc260aa26eeb76aa92040169cccefe52d"
DISK="698d8dcd89aecf00830628cc55b1e135d53bf756f1d971549690ca36178b7394"


def read(path,pin):
    data=Path(path).read_bytes(); assert sha256(data).hexdigest()==pin
    return json.loads(data)


def digest(path):
    import hashlib
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def record(path,v):
    with Path(path).open("x") as f:print(json.dumps(v,sort_keys=True,allow_nan=False),file=f)


def frames(k):
    unit=16*(old.ROLE+old.MID);off,n=old.OFF[k]
    raw=os.pread(old.FDS[0],unit,k*unit)
    t=os.pread(old.FDS[1],16*old.TAIL,k*16*old.TAIL) if k//14%2==0 else None
    bank=os.pread(old.FDS[2],n,off)
    return encode(k,raw[:16*old.ROLE],raw[16*old.ROLE:],t,bank,old.FLAGS[k//14],old.CODEC)


def build():
    rows=read("../../census.json",CENSUS)["records"];old.verify_inputs()
    plan=read("../budget.json",PLAN)["dual"];disk=read("../disk.json",DISK)["dual"]
    assert len(rows)==448 and disk["variants"]==[154] and 154 not in plan["group_ids"] and 154//14%2
    sizes={s:sum(r["lengths"][s] for r in rows) for s in range(4)};sizes[4]=rows[154]["lengths"][0]
    assert shutil.disk_usage(".").free>=sum(sizes.values())+(256<<20)
    entries=[[],[]]; extra=[]; output={}
    with ExitStack() as stack:
        for name in ("split","flat"):Path(name).mkdir(mode=0o700)
        for s,n in sizes.items():
            path=Path("flat" if s>=3 else "split")/f"{s}.pack"
            f=stack.enter_context(path.open("xb"));os.posix_fallocate(f.fileno(),0,n);output[s]=f
        with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context("fork"),initializer=old.init) as pool:
            for start in range(0,448,4):
                for k,(allframes,mode) in zip(range(start,start+4),pool.map(frames,range(start,start+4)),strict=True):
                    r=rows[k];assert r["k"]==k and r["mode"]==mode
                    for s,v in enumerate(allframes):
                        if v is None:assert not r["lengths"][s];continue
                        h=sha256(v).digest();assert h.hex()==r["wire"][s] and len(v)==r["lengths"][s]
                        e=(k,s,output[s].tell(),len(v),h)
                        entries[int(s==3)].append(e);assert output[s].write(v)==len(v)
                        if k==154 and s==0:
                            extra.append((k,4,0,len(v),h));assert output[4].write(v)==len(v)
                if start%32==28:print("materialized",start+4,flush=True)
        for s,f in output.items():assert f.tell()==sizes[s];f.flush();os.fsync(f.fileno())
    assert len(extra)==1
    receipt={}
    for a,arm in enumerate(("split","flat")):
        root=Path(arm);raw=make_index(entries[a])
        assert raw==Path(f"../../census-{'static' if a else 'harp'}.idx").read_bytes()
        if a:raw=make_index(entries[a]+extra)
        parse_index(raw,{s:n for s,n in sizes.items() if (s>=3)==bool(a)})
        with (root/"index.bin").open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
        members={p.name:[p.stat().st_size,p.stat().st_blocks*512,digest(p)] for p in sorted(root.iterdir())}
        total=sum(z[0] for z in members.values());allocated=sum(z[1] for z in members.values())
        assert total==(disk["used"] if a else disk["cap"]) and all(z[1]>=z[0] for z in members.values())
        receipt[arm]=dict(files=members,total=total,allocated=allocated,index=sha256(raw).hexdigest())
    record("banks.json",receipt)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    build()
