"""Create one private literal bank from local packed stages, never an intact checkpoint."""
from contextlib import ExitStack
from hashlib import file_digest,sha256
import json
import os
from pathlib import Path
import shutil
import sys

from gate_wire import frame,open_frame
from literal_transport import INDEX,SIZES,geometry,literal_group
from physical_gate_index import make_index,parse_index
from price_online_lease import catalog,checked,PLAN
from serve_middle_bank import BANK
from build_middle_physical import CENSUS,DISK,FRONT


def dump(path,v):
    with path.open("x") as f:
        print(json.dumps(v,sort_keys=True,allow_nan=False),file=f)


def build(dest):
    old=Path.cwd()
    expected,_=geometry()
    if dest.exists() or expected>2<<30 or shutil.disk_usage(dest.parent).free<expected+(512<<20):
        raise ValueError("need a new destination and sufficient private disk space")
    rows=checked(old/"../../census.json",CENSUS)["records"]
    if [r["k"] for r in rows]!=list(range(448)) or catalog("split")[0]!=INDEX:
        raise ValueError("incorrect source catalog")
    dest.mkdir(mode=0o700)
    root=dest/"variant"/"literal"
    packs=root/"split"
    packs.mkdir(parents=True,mode=0o700)
    for origin,new,pin in ((old/"../../census.json",dest/"census.json",CENSUS),
        (old/"../../frontier.json",dest/"frontier.json",FRONT),
        (old/"../budget.json",root.parent/"budget.json",PLAN),(old/"../disk.json",root.parent/"disk.json",DISK)):
        checked(origin,pin)
        shutil.copyfile(origin,new)
    entries=[]
    sources=[Path(os.environ["B"])/"base.pack",Path(os.environ["P"])/"mid.pack",Path(os.environ["P"])/"tail.pack"]
    with ExitStack() as stack:
        fds=[stack.enter_context(p.open("rb")) for p in sources]
        fs=[stack.enter_context((packs/f"{s}.pack").open("xb")) for s in range(3)]
        def read(k,s):
            return os.pread(fds[s].fileno(),SIZES[s],k*SIZES[s])
        for k,row in enumerate(rows):
            dep=bytes(32)
            for s,wire in literal_group(k,14,SIZES,row["raw"],read,frame):
                body,n,pin=open_frame(k,s,wire,dep)
                if (len(wire)!=SIZES[s]+4096 or n!=SIZES[s] or body[:1]!=b"\0"
                        or sha256(body[1:]).digest()!=pin or pin.hex()!=row["raw"][s]):
                    raise ValueError("wrong literal frame")
                dep=sha256(wire).digest()
                entries.append((k,s,fs[s].tell(),len(wire),dep))
                if fs[s].write(wire)!=len(wire): raise OSError("short literal write")
        for f in fs:
            f.flush()
            os.fsync(f.fileno())
    index=make_index(entries)
    sizes={s:(packs/f"{s}.pack").stat().st_size for s in range(3)}
    if len(parse_index(index,sizes))!=1120 or len(index)!=INDEX or sum(sizes.values())+INDEX!=expected:
        raise ValueError("incomplete aligned bank")
    with (packs/"index.bin").open("xb") as f:
        f.write(index); f.flush(); os.fsync(f.fileno())
    files={}
    for path in sorted(packs.iterdir()):
        stat=path.stat()
        with path.open("rb") as f:
            files[path.name]=[stat.st_size,stat.st_blocks*512,file_digest(f,"sha256").hexdigest()]
    allocated=sum(r[1] for r in files.values())
    if not expected<=allocated<=2<<30:
        raise ValueError("literal disk budget or allocation mismatch")
    dump(root/"banks.json",{"split":dict(files=files,index=sha256(index).hexdigest(),total=expected,allocated=allocated)})
    return dict(literal=sha256((root/"banks.json").read_bytes()).hexdigest(),old=BANK,census=CENSUS,
                entries=len(entries),bank_bytes=expected,allocated=allocated,index_bytes=INDEX)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("checks required")
    print(json.dumps(build(Path(sys.argv[1])),sort_keys=True))
