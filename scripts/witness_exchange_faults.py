"""Read one real recipient via O_DIRECT; only private memory copies are corrupted."""
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
from harpq.integrity import sha256_file as H
from exchange_receipt import DESIGN
from lanecat import catalog
from ram_exchange import VerifiedPairs
try:from harpq.lane_group_auth import GroupAuth
except ModuleNotFoundError as exc:
    if exc.name!="harpq.lane_group_auth":raise
    from lane_group_auth import GroupAuth


def witness():
    ex,p,gq,twin=(Path(os.environ[k]) for k in ("EX","P","GQ","TWIN"))
    assert H(ex/"design.json")==DESIGN
    row=json.loads((ex/"design.json").read_bytes())["rows"][42]
    sizes=(8*327680,8*139264);meta,_=catalog(p)
    indexes=[]
    for n in ("mid.idx","tail.idx"):
        assert H(p/n)==meta["files"][n][1];indexes.append((p/n).read_bytes())
    mid,tail=indexes
    crc_path=Path(os.environ["C"]);sha_path=Path("/usr/lib/x86_64-linux-gnu/libcrypto.so.3")
    assert H(gq/"lane.so")=="fc7a9dfd1f6b533ec34eeb5ebec9712ba188e6127982af53856e53e2e0860f3e"
    assert H(crc_path)=="5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c"
    assert H(sha_path)=="5385f0436ac2e284ba8c5fb1488874057c29c04be72dea32add832694f381e28"
    auth=GroupAuth(gq/"lane.so",2,ctypes.CDLL(str(crc_path)).hq_crc32c,ctypes.CDLL(str(sha_path)).SHA256)
    fd=os.open(twin/"coupled.pack",os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT)
    try:
        assert os.fstat(fd).st_size==1596<<20
        with mmap.mmap(-1,sizes[0]) as a,mmap.mmap(-1,sizes[1]) as b:
            assert os.preadv(fd,[a,b],row//8*sum(sizes))==sum(sizes)
            original=(bytes(a),bytes(b))
    finally:os.close(fd)
    passed=[]
    for fault in ("none","middle_body","middle_crc","middle_sha","base_parent"):
        buf=[bytearray(x) for x in original];ix=bytearray(mid);at=(row+7)*104
        if fault=="middle_body":buf[1][-1]^=1
        if fault in ("middle_crc","middle_sha","base_parent"):
            ix[at+{"middle_crc":4,"middle_sha":40,"base_parent":72}[fault]]^=1
        def read(k,r):
            auth.verify(k,buf[k],bytes(ix),tail,r);return buf[k]
        cache=VerifiedPairs([row],sizes)
        try:
            cache.read(0,row,read);cache.read(1,row,read)
        except ValueError:
            assert fault!="none" and not cache.values and cache.bytes==0 and cache.pending is None
            passed.append(fault);continue
        assert fault=="none" and cache.bytes==sum(sizes)
        buf[0][-1]^=1;buf[1][-1]^=1
        def no_read(*_):raise AssertionError("RAM hit reread a file")
        assert tuple(cache.read(k,row,no_read) for k in (0,1))==original
        assert cache.hits==1
    assert len(passed)==4
    return dict(design=DESIGN,row=row,bytes=sum(sizes),intact_after_scratch_reuse=True,
                rejected=passed,hashes=[hashlib.sha256(x).hexdigest() for x in original])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    print(json.dumps(witness(),sort_keys=True))
