"""Physically compile two known endpoints from the sealed, independently produced frames."""
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import shutil
from build_middle_physical import CENSUS,DISK,FRONT,PLAN,digest,read,record
from gate_frontier import best_flat
from middle_language import table
from middle_seekable import accesses,recipe
from physical_gate_index import make_index,parse_index


def build():
    banks=read("banks.json","d7dfddcf424315deab74b6c5c93864b8e502cbb5066a2548ea21ff9653b3762d")
    rows=read("../../census.json",CENSUS)["records"];front=read("../../frontier.json",FRONT)
    mask=table("dual",read("../budget.json",PLAN)).ravel()
    cap=read("../disk.json",DISK)["dual"]["cap"]
    sizes={0:0,1:0};candidates=[];lengths=[]
    for i,r in enumerate(rows):
        a,b=recipe(i,mask[i]);lo,inc=(sum(r["lengths"][s] for s in v) for v in (a,b))
        sizes[0]+=lo;sizes[1]+=inc;lengths.append((lo,inc))
        candidates.append((i,3735552 if i//14%2 else 4718592,lo+inc))
    index_size=((64+64*(448+448-int(mask.sum()))+4095)//4096)*4096
    footprint=sum(sizes.values())+index_size
    used,_,slots=best_flat(candidates,210<<20);slot=set(slots)
    def price(cohort):
        return 6851395584+9*index_size+sum(lengths[k][s] for j in range(9) for k in range(448)
                                         for s in accesses(mask[k],j,k in cohort))
    quote=dict(logical=footprint,index=index_size,packs=sizes,slot_bytes=used,slots=slots,
               frozen_bill=price(set(front["static_high_groups"])),optimal_bill=price(slot),cap=cap)
    record("seek-quote.json",quote)
    if footprint>cap:return
    assert shutil.disk_usage(".").free>footprint+(128<<20)
    out=Path("seekable");out.mkdir(mode=0o700);entries=[]
    with ExitStack() as stack:
        indexes={};files={};dest={}
        for src in ("split","flat"):
            members=banks[src]["files"];root=Path(src)
            ix=(root/"index.bin").read_bytes()
            assert sha256(ix).hexdigest()==banks[src]["index"]
            size={int(n.split(".")[0]):v[0] for n,v in members.items() if n!="index.bin"}
            indexes.update(parse_index(ix,size))
            files.update({s:stack.enter_context((root/f"{s}.pack").open("rb")) for s in size})
        for s,n in sizes.items():
            dest[s]=stack.enter_context((out/f"{s}.pack").open("xb"));os.posix_fallocate(dest[s].fileno(),0,n)
        for k,r in enumerate(rows):
            for s,parts in enumerate(recipe(k,mask[k])):
                if not parts:continue
                chunks=[]
                for orig in parts:
                    o,n,pin=indexes[k,orig];raw=os.pread(files[orig].fileno(),n,o)
                    assert len(raw)==n and sha256(raw).digest()==pin and pin.hex()==r["wire"][orig]
                    chunks.append(raw)
                v=b"".join(chunks);assert len(v)==lengths[k][s]
                entries.append((k,s,dest[s].tell(),len(v),sha256(v).digest()))
                assert dest[s].write(v)==len(v)
        for s,f in dest.items():assert f.tell()==sizes[s];f.flush();os.fsync(f.fileno())
    ix=make_index(entries);assert len(ix)==index_size and len(parse_index(ix,sizes))==679
    with (out/"index.bin").open("xb") as f:f.write(ix);f.flush();os.fsync(f.fileno())
    members={p.name:[p.stat().st_size,p.stat().st_blocks*512,digest(p)] for p in sorted(out.iterdir())}
    assert sum(v[0] for v in members.values())==footprint and all(v[1]>=v[0] for v in members.values())
    record("seek-bank.json",dict(files=members,index=sha256(ix).hexdigest(),allocated=sum(v[1] for v in members.values()),
                                  quote=digest(Path("seek-quote.json"))))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    build()
