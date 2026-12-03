"""Replay preselected G19 reads using exact, bounded O_DIRECT ranges; no timing inference."""
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import sys

from budget_scope import cgroup,read_bytes
from paid_extents import ranges
from price_online_lease import SPLIT,SEEK,catalog,checked
from quote_protected_extents import run as price


def replay(base,qs):
    priced=price(base)
    if priced!=checked(qs,"fecb51044bdadbd25c162e3ed68e0c64b3dc1f1594cd841cc8fcd14acfabee0b"):
        raise ValueError("offline quote changed before issuing any I/O")
    cap=priced["cap"]
    cg=cgroup(1)
    result={}
    for arm,trfile,pin in (
        ("split","reads.json","0c4190d32ed75a115517091f042d9a7e29dfde26170ce7ab2a8cc7c7140358b6"),
        ("seekable","control/seek-reads.json","fc7aebb421a920b946e4b85d8fb5f1242ebe407a55fe0a4596549af0fbd17131")):
        ixsize,index=catalog(arm)
        meta=(checked("banks.json",SPLIT)["split"] if arm=="split" else checked("seek-bank.json",SEEK))
        report=[]
        with ExitStack() as stack:
            fds={}
            for name,(n,_,_) in meta["files"].items():
                stage=-1 if name=="index.bin" else int(name.split(".")[0])
                fd=os.open(Path(arm)/name,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
                stack.callback(os.close,fd)
                if os.fstat(fd).st_size!=n or not fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT:
                    raise ValueError("wrong direct file")
                fds[stage]=fd
            buf=stack.enter_context(mmap.mmap(-1,cap))
            for trace,expected in zip(checked(base/trfile,pin),priced["arms"][arm],strict=True):
                want=ranges(trace,arm,14,cap)
                calls=paid=verified=0
                guest0=read_bytes()
                for stage,off,n,frames in want:
                    with memoryview(buf)[:n] as v:
                        got=os.preadv(fds[stage],[v],off)
                        if got!=n:
                            raise OSError("short coalesced read")
                        calls+=1
                        paid+=got
                        end=off
                        for k,s,o,length in frames:
                            if s!=stage or o!=end:
                                raise ValueError("unregistered gap or file crossing")
                            if k<0:
                                ent=(0,ixsize,bytes.fromhex(meta["index"]))
                            else:
                                ent=index[k,s]
                            if ent[:2]!=(o,length) or sha256(v[o-off:o-off+length]).digest()!=ent[2]:
                                raise ValueError("wrong indexed frame in merged buffer")
                            verified+=1
                            end+=length
                        if end!=off+n:
                            raise ValueError("extra bytes in ring")
                guest=read_bytes()-guest0
                if ((calls,paid,verified)!=(expected["after"],expected["bytes"],expected["before"])
                        or guest<paid):
                    raise ValueError("physical read receipt doesn't match frame coverage")
                report.append(dict(calls=calls,paid=paid,verified=verified,guest=guest))
        result[arm]=report
    return dict(arms=result,ring=cap,positions=priced["positions"],host_peak=int((cg/"memory.peak").read_text()),
                scope=cg.name,measured_coalesced_reads=True,live_selection=False,latency_measured=False)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("require index integrity checks")
    print(json.dumps(replay(Path(sys.argv[1]),Path(sys.argv[2])),sort_keys=True))
