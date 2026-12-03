"""Independently reopen both packs, check original dependencies and actual reads."""
from contextlib import ExitStack
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path

from gate_wire import HDR, ZERO, open_frame, pad
from physical_gate_index import parse_index
from price_online_lease import SPLIT, checked
from unionpkg.two_endpoint_union import wanted

CENSUS="19c4033aa9f5cc26dfb065e00972014fc08e7ea3115210e2d9174c725689eab0"


class Direct:
    def __init__(self,root,files,stack):
        self.files={}
        for name,(n,_,pin) in files.items():
            fd=os.open(root/name,os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT)
            stack.callback(os.close,fd)
            key=-1 if name=="index.bin" else int(name.split(".")[0])
            assert os.fstat(fd).st_size==n
            self.files[key]=fd,n,pin
        self.buf=stack.enter_context(mmap.mmap(-1,8<<20))

    def read(self,s,offset,n):
        with memoryview(self.buf)[:n] as v:
            assert n<=len(self.buf) and os.preadv(self.files[s][0],[v],offset)==n
            self.count+=1;self.paid+=n
            return bytes(v)

    def start(self):
        self.count=self.paid=0
        _,n,pin=self.files[-1];index=self.read(-1,0,n)
        assert sha256(index).hexdigest()==pin
        self.ix=parse_index(index,{s:v[1] for s,v in self.files.items() if s>=0})

    def extent(self,k,s):
        offset,n,pin=self.ix[k,s]
        wire=self.read(s,offset,n);assert sha256(wire).digest()==pin
        return wire


def check(out):
    census=checked("../../census.json",CENSUS)["records"]
    src=checked("banks.json",SPLIT)["split"];dst=json.loads((out/"union-bank.json").read_bytes())
    stats={}
    with ExitStack() as stack:
        a=Direct(Path("split"),src["files"],stack);b=Direct(out/"mask-free",dst["files"],stack)
        cache=[{},{}]
        for phase in ("low","high","warm","mixed"):
            if phase=="mixed":
                for resident in cache:
                    for k in list(resident):
                        if k%3==0:del resident[k]
            a.start();b.start();root=sha256();warm=highs=0
            assert (len(a.ix),len(b.ix))==(1120,896)
            for k in range(448):
                even=k//14%2==0
                bit=sha256(f"union-mixed-v1:{k}".encode()).digest()[0]
                high=phase in ("high","warm") or (phase=="mixed" and bit<128)
                cached=even and (phase=="warm" or (phase=="mixed" and k%3!=0))
                hit=high and cached;warm+=hit;highs+=high
                stages=[0]+([1] if even or high else [])+([2] if even and high and not hit else [])
                old=[a.extent(k,s) for s in stages]
                packed=[b.extent(k,s) for s in wanted(k,high,cached)]
                first=packed[0]
                cut=pad(HDR.size+HDR.unpack_from(first)[4])
                assert (len(first)>cut)==even and 0<cut<=len(first)
                new=[first[:cut]]+([first[cut:]] if even else [])+packed[1:]
                assert old==new and len(old)==len(stages)
                for arm,frames in enumerate((old,new)):
                    dep=ZERO;ids=[]
                    for s,wire in zip(stages,frames,strict=True):
                        payload,n,raw_id=open_frame(k,s,wire,dep)
                        dep=sha256(wire).digest()
                        assert raw_id.hex()==census[k]["raw"][s] and dep.hex()==census[k]["wire"][s]
                        ids.append(raw_id)
                        if s==2:
                            assert payload[:1]==bytes(1) and len(payload)==n+1 and sha256(payload[1:]).digest()==raw_id
                            if phase=="high":cache[arm][k]=(sha256(frames[-2]).digest(),payload[1:])
                    if hit:
                        parent,raw=cache[arm][k];assert dep==parent
                        pin=sha256(raw).digest();assert pin.hex()==census[k]["raw"][2]
                        ids.append(pin)
                    if arm==0:expected=ids
                    else:assert ids==expected
                root.update(bytes([len(expected)]));root.update(b"".join(expected))
            saved=sum(k//14%2==0 and (phase!="mixed" or k%3!=0) for k in range(448)) if phase!="low" else 0
            assert len(cache[0])==len(cache[1])==saved
            assert a.paid-b.paid==src["files"]["index.bin"][0]-dst["files"]["index.bin"][0]
            assert a.count-b.count==224
            stats[phase]=dict(bytes=[a.paid,b.paid],extents=[a.count,b.count],highs=highs,
                              used_terminal_hits=warm,retained_bytes=saved*983040,effective_sources=root.hexdigest())
        assert 0<stats["mixed"]["used_terminal_hits"]<224 and 0<stats["mixed"]["highs"]<448
        assert stats["warm"]["effective_sources"]==stats["high"]["effective_sources"]
    return dict(per_phase=stats,logical=[src["total"],dst["logical"]],allocated=[src["allocated"],dst["allocated"]],
                native_cache_bytes=224*983040,physical_device_traffic_measured=False)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    print(json.dumps(check(Path(os.environ["OUT"])),sort_keys=True))
