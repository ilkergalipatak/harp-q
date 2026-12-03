"""Abort/detach tests with real O_DIRECT and real CUDA-host packet proofs; no file mutations."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import mmap
import os
from pathlib import Path
from threading import Event
from harpq.integrity import sha256_file as H
from lanecat import catalog
from group_lookahead import PairPipeline
from run_lane_auth_clock import GroupAuth


def verify():
    p,gq,twin=(Path(os.environ[k]) for k in ("P","GQ","TWIN"))
    sizes=(2621440,1114112);size=sum(sizes);meta,_=catalog(p)
    idx=[]
    for n in ("mid.idx","tail.idx"):
        assert H(p/n)==meta["files"][n][1];idx.append((p/n).read_bytes())
    assert H(gq/"lane.so")=="fc7a9dfd1f6b533ec34eeb5ebec9712ba188e6127982af53856e53e2e0860f3e"
    assert H(Path(os.environ["C"]))=="5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c"
    assert H(Path("/usr/lib/x86_64-linux-gnu/libcrypto.so.3"))=="5385f0436ac2e284ba8c5fb1488874057c29c04be72dea32add832694f381e28"
    auth=GroupAuth(gq/"lane.so",2,C.CDLL(os.environ["C"]).hq_crc32c,C.CDLL("libcrypto.so.3").SHA256)
    logs={}
    for case in ("healthy","short_next","corrupt_first"):
        issued=[];returned=[];accepted=[];started=Event();resume=Event();errors=[]
        with ExitStack() as ctx:
            fd=os.open(twin/"coupled.pack",os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT);ctx.callback(os.close,fd)
            end=os.fstat(fd).st_size;assert end==1596<<20
            slots=[[ctx.enter_context(mmap.mmap(-1,n)) for n in sizes] for _ in range(2)]
            pool=ctx.enter_context(ThreadPoolExecutor(1))
            def fetch(row,slot):
                issued.append(row)
                if case=="corrupt_first" and row==8:
                    started.set()
                    if not resume.wait(5):raise TimeoutError("no abort signal")
                off=end if case=="short_next" and row==8 else row//8*size
                n=os.preadv(fd,slots[slot],off);returned.append([row,n]);return n
            pipe=PairPipeline(pool.submit,fetch,size,groups=3,layers=1,ahead=True)
            try:
                for row in (0,8,16):
                    slot=pipe.take(row)
                    if case=="corrupt_first" and row==0:
                        assert started.wait(5);slots[slot][1][-1]^=1  # RAM only
                    for k in (0,1):auth.verify(k,slots[slot][k],*idx,row)
                    accepted.append(row)
                assert pipe.finish()==(3,2)
            except (ValueError,OSError) as exc:
                errors.append(str(exc))
            finally:
                resume.set();pipe.drain()
            assert pipe.pending is None and [r for r,_ in returned]==issued
        wanted={"healthy":([0,8,16],[0,8,16],[]),"short_next":([0,8],[0],["short direct coupled-group read"]),
                "corrupt_first":([0,8],[],["packet group failed extent, CRC, SHA or dependency check"])}
        assert (issued,accepted,errors)==wanted[case]
        logs[case]=dict(returned=returned,admitted=accepted,errors=errors)
    return logs


if __name__=="__main__":
    if not __debug__:raise RuntimeError("research checks require assertions")
    print(json.dumps(verify(),sort_keys=True))
