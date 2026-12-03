"""Materialize only G29's middle file; hard-linked input packs are never opened for writing."""
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import sys

from build_literal_transport import CENSUS, DISK, FRONT, PLAN, dump
from gate_wire import decode_mid, frame, open_frame, ZERO
from literal_transport import hybrid_extent, INDEX, SIZES
from physical_gate_index import make_index, parse_index
from price_anchor_parent import Rans
from price_online_lease import catalog, checked, SPLIT
from replay_online_lookup import LIB

LITERAL="621039758746fc714b9b857ccae9c81446d93fbcb0aa5f20538dc858161f0640"


def wire(file,index,k,s):
    off,n,digest=index[k,s]
    data=os.pread(file.fileno(),n,off)
    if len(data)!=n or sha256(data).digest()!=digest:
        raise ValueError("unsealed or short source frame")
    return data


def build(dest,previous):
    if dest.exists() or shutil.disk_usage(dest.parent).free<700<<20:
        raise ValueError("need a new destination and space for the private middle")
    old=Path.cwd()
    src=previous/"bank/variant/literal"
    lit=checked(src/"banks.json",LITERAL)["split"]
    idx=(src/"split/index.bin").read_bytes()
    if sha256(idx).hexdigest()!=lit["index"]:
        raise ValueError("changed literal index")
    ix=parse_index(idx,{s:lit["files"][f"{s}.pack"][0] for s in range(3)})
    _,coded=catalog("split")
    lib=old/"online-lease.5elRAF/rans-pair.so"
    if sha256(lib.read_bytes()).hexdigest()!=LIB:
        raise ValueError("unqualified offline decoder")
    codec=Rans(lib)
    dest.mkdir(mode=0o700)
    root=dest/"variant/hybrid"
    packs=root/"split"
    packs.mkdir(mode=0o700,parents=True)
    for origin,target,pin in ((old/"../../census.json",dest/"census.json",CENSUS),
            (old/"../../frontier.json",dest/"frontier.json",FRONT),
            (old/"../budget.json",root.parent/"budget.json",PLAN),(old/"../disk.json",root.parent/"disk.json",DISK)):
        checked(origin,pin)
        shutil.copyfile(origin,target)
    census=checked(dest/"census.json",CENSUS)["records"]
    entries=[]
    for stage in (0,2):
        os.link(src/"split"/f"{stage}.pack",packs/f"{stage}.pack")
    with ExitStack() as stack:
        inputs=[stack.enter_context((src/"split"/f"{s}.pack").open("rb")) for s in range(3)]
        old_mid=stack.enter_context((old/"split/1.pack").open("rb"))
        out=stack.enter_context((packs/"1.pack").open("xb"))
        for k in range(448):
            dep=ZERO
            for s in range(2 if k//14%2 else 3):
                data=wire(inputs[s],ix,k,s)
                payload,n,pin=open_frame(k,s,data,dep)
                if (payload[:1]!=b"\0" or len(payload)-1!=n or n!=SIZES[s] or
                    sha256(payload[1:]).digest()!=pin or pin.hex()!=census[k]["raw"][s]):
                    raise ValueError("unverified literal endpoint or parent")
                if s==0:
                    base=payload[1:]
                if s==1 and k//14%2:
                    previous_wire=wire(old_mid,coded,k,s)
                    body,raw_n,raw_pin=open_frame(k,s,previous_wire,coded[k,0][2])
                    if (raw_n!=n or raw_pin!=pin or body[:1]!=b"\1" or
                            decode_mid(body,base,codec)!=payload[1:]):
                        raise ValueError("old optional payload does not recover the same quantized bits")
                    data=frame(k,s,payload[1:],body,dep)
                    if len(data)!=len(previous_wire) or open_frame(k,s,data,dep)!=(body,n,pin):
                        raise ValueError("changed optional wire price or broken dependency")
                off,size=hybrid_extent(k,s)
                if size!=len(data) or (s==2 and size!=coded[k,s][1]):
                    raise ValueError("unexpected frame length")
                if s==1:
                    if out.tell()!=off or out.write(data)!=size: raise OSError("wrong middle extent")
                elif ix[k,s][:2]!=(off,size):
                    raise ValueError("wrong shared file offset")
                dep=sha256(data).digest()
                entries.append((k,s,off,size,dep))
        out.flush()
        os.fsync(out.fileno())
    idx=make_index(entries)
    with (packs/"index.bin").open("xb") as f:
        f.write(idx); f.flush(); os.fsync(f.fileno())
    files={}
    for path in sorted(packs.iterdir()):
        st=path.stat()
        with path.open("rb") as f: h=file_digest(f,"sha256").hexdigest()
        files[path.name]=[st.st_size,st.st_blocks*512,h]
        if path.name in ("0.pack","2.pack") and files[path.name]!=lit["files"][path.name]:
            raise ValueError("changed shared bank")
    total=sum(v[0] for v in files.values());allocated=sum(v[1] for v in files.values())
    if (len(idx)!=INDEX or len(parse_index(idx,{s:files[f"{s}.pack"][0] for s in range(3)}))!=1120
            or total!=1894719488 or not total<=allocated<=2<<30):
        raise ValueError("incorrect physical bank")
    dump(root/"banks.json",{"split":dict(files=files,index=sha256(idx).hexdigest(),total=total,allocated=allocated)})
    return dict(old=SPLIT,source=LITERAL,hybrid=sha256((root/"banks.json").read_bytes()).hexdigest(),
                bank_bytes=total,allocated=allocated,new_allocated=files["1.pack"][1]+files["index.bin"][1],
                all_odd_middles=224,all_even_tails=224,index_bytes=INDEX)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("active checks required")
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2])),sort_keys=True))
