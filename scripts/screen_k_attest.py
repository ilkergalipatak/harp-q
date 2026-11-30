"""Publish after canonical checks, then measure first-read verification only (not GPU throughput)."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from audit_k_tail import MANIFEST, bounded, need, sha256_file
from harpq.k_attest import attested_reader, enroll
from harpq.k_cold import counted_reader

PROFILE = "9a227021541e9ebbff59a3c4bb15833d3b3d379994392f38a45b732968a06d63"
CRC = "5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c"


def qualify(plain, candidate, first_ms):
    need(len(plain) == len(candidate) == 2 and first_ms > 0, "incomplete mechanism screen")
    costs = [[(v["auth_ns"]+v["setup_ns"])/1e6 for v in arm] for arm in (plain,candidate)]
    delta = [a-b for a,b in zip(*costs, strict=True)]
    gain = mean(delta)/mean(costs[0]); fraction = mean(delta)/first_ms
    return {"pass": min(delta)>0 and gain>=.31 and fraction>=.1, "saving_ms":delta,
            "gain":gain, "profile_ttft_fraction":fraction}


def inputs(root, library):
    from harpq.mistral_packing import native_checksum
    need(sha256_file(library) == CRC, "unqualified CRC32C library")
    index = {n:m for n,m in bounded(root/"manifest.json",MANIFEST)["index"].items() if n.startswith("blk.")}
    need(len(index)==224, "incomplete decoder")
    return index,native_checksum(library)


def prepare(a):
    start=perf_counter_ns(); index,crc=inputs(a.packs,a.crc)
    blob=enroll(a.packs,index,MANIFEST,checksum=crc)
    with a.table.open("xb") as f:
        f.write(blob); f.flush(); os.fsync(f.fileno())
    a.table.chmod(0o400)
    return dict(manifest=MANIFEST,table=sha256(blob).hexdigest(),bytes=len(blob),
                frames=sum(len(m["size"]) for m in index.values()),file=sum(sum(m["size"]) for m in index.values()),
                ns=perf_counter_ns()-start)


def screen(a):
    index,crc=inputs(a.packs,a.crc); prev=bounded(a.profile/"audit.json",PROFILE)
    cases={}; grades={}; identity=None
    for g in (2,4):
        key=f"p0-g{g}-r1-own-plain"
        ref=bounded(a.profile/"out"/key/"packet/run.json",prev["cases"][key]["run"])
        spec=ref["steps"][0]["traffic"]
        for rep in (0,1):
            for mode in (("parallel","attested") if (rep+g//2)%2 else ("attested","parallel")):
                start=perf_counter_ns()
                cls=counted_reader("parallel") if mode=="parallel" else attested_reader(a.table,a.pin,MANIFEST)
                with cls(a.packs,index,checksum=crc) as reader:
                    reader.select(index.keys()-ref["slots"].keys())
                    setup=perf_counter_ns()-start
                    spans=[]; digest=sha256()
                    for name,depth,aligned,uploaded in spec:
                        parts,bill=reader.load(name,depth,observe=lambda read,auth:spans.append((read,auth)))
                        need((len(parts),bill,sum(map(len,parts)))==(depth,aligned,uploaded),"partial request")
                        for b in parts:digest.update(sha256(b).digest())
                        del parts
                    sig=digest.hexdigest()
                    if identity is None:identity=sig
                    ledger=reader.auth_receipt()
                    need(identity==sig and ledger["frames"]==len(spans)==480 and ledger["bytes"]==4187357184
                         and ledger["checked"]==0,"wrong canonical output or demand")
                    cases[g,rep,mode]=dict(auth_ns=sum(v[1] for v in spans),read_ns=sum(v[0] for v in spans),
                                            setup_ns=setup,ledger=ledger,sig=sig)
        grades[g]=qualify(*([cases[g,i,m] for i in (0,1)] for m in ("parallel","attested")),
                          prev["summary"][str(g)]["trace"]["first"])
    return dict(manifest=MANIFEST,pin=a.pin,profile=PROFILE,grades=grades,
                cases={f"{g}-{i}-{m}":v for (g,i,m),v in cases.items()},gpu_clock=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="action",required=True)
    for name in ("prepare","screen"):
        q=sub.add_parser(name)
        for n in ("packs","crc","table"):q.add_argument(n,type=Path)
        if name=="screen":
            q.add_argument("pin");q.add_argument("profile",type=Path)
    a=p.parse_args();print(json.dumps((prepare if a.action=="prepare" else screen)(a),sort_keys=True,allow_nan=False))
