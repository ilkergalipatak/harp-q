"""Run the unchanged teacher-forced physical graph with a compiled two-endpoint source."""
import fcntl
from hashlib import sha256
import mmap
import os
from pathlib import Path
from unittest.mock import patch

from build_middle_physical import CENSUS,PLAN,read
from gate_wire import HDR,ZERO,bundle,checked,decode_mid,decode_parent,decode_static,open_frame,pad
from middle_language import table
from price_anchor_parent import Rans
import run_middle_physical as live
from serve_middle_bank import Bank,calibration,device,expand,native_even,t

SEEK="ed3069401c68640a8855986c88ef6f596540f5f81093591abd06c8a9615b5a02"


class Seek(Bank):
    def __init__(self,arm):
        assert arm=="seekable";self.arm=arm;root=Path(arm)
        self.rows=read("../../census.json",CENSUS)["records"]
        self.mask=table("dual",read("../budget.json",PLAN)).ravel()
        meta=read("seek-bank.json",SEEK);quote=read("seek-quote.json",meta["quote"])
        self.eligible=set(quote["slots"]);assert quote["slot_bytes"]==219807744
        self.idxsize,_,self.pin=meta["files"]["index.bin"];self.fd={};self.size={}
        for name,(n,_,_) in meta["files"].items():
            s=-1 if name=="index.bin" else int(name.split(".")[0])
            self.fd[s]=os.open(root/name,os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT)
            assert os.fstat(self.fd[s]).st_size==n and fcntl.fcntl(self.fd[s],fcntl.F_GETFL)&os.O_DIRECT
            if s!=-1:self.size[s]=n
        self.buf=mmap.mmap(-1,8<<20);self.codec=Rans(Path("rans.so"))
        self.cent,self.flag=calibration(Path(os.environ["P"]))
        self.mu=t.from_numpy(self.cent.copy()).cuda();self.flags=t.from_numpy(self.flag.copy()).cuda()
        self.cache={};self.trace=[];self.hits=[];self.j=-1;self.paid=0

    def extent(self,k,s):
        o,n,pin=self.index[k,s];raw=self.io(k,s,o,n)
        assert sha256(raw).digest()==pin
        return raw

    def inner(self,k,s,raw,dep):
        b,n,pin=open_frame(k,s,raw,dep)
        assert pin.hex()==self.rows[k]["raw"][s]
        return b,n,pin

    def get(self,k):
        j=self.j;i=k//14;odd=i%2;switched=not self.mask[k]
        live_high=3<=j<=6;mu=self.mu[i];flag=self.flags[i]
        if k in self.cache:
            assert k in self.eligible and 4<=j<=6
            v=self.cache[k];self.hits.append((j,k,3,v.nbytes))
        else:
            raw=self.extent(k,0)
            if not switched:
                b,n,pin=self.inner(k,3,raw,ZERO)
                v=device(checked(decode_static(b,k,self.flag[i],self.codec),n,pin))
            else:
                end=pad(HDR.size+HDR.unpack_from(raw)[4])
                assert 0<end<=len(raw) and (end==len(raw))==bool(odd)
                fp=raw[:end];b,n,pin=self.inner(k,0,fp,ZERO);p=checked(decode_parent(b,self.codec),n,pin)
                m=None
                if not odd or live_high:
                    fm=self.extent(k,1) if odd else raw[end:]
                    b,n,pin=self.inner(k,1,fm,sha256(fp).digest())
                    m=checked(decode_mid(b,p,self.codec),n,pin)
                if not live_high:return expand(device(p),mu,flag,None if odd else device(m))
                tail=None
                if not odd:
                    b,n,pin=self.inner(k,2,self.extent(k,1),sha256(fm).digest())
                    assert b[:1]==bytes(1);tail=checked(b[1:],n,pin)
                packed=bundle((p,m,tail),self.flag[i])
                assert sha256(packed).hexdigest()==self.rows[k]["raw"][3]
                v=device(packed)
            if j==3 and k in self.eligible:self.cache[k]=v
        return expand(v[:2621440],mu,flag,v[2621440:]) if odd else native_even(v,flag,True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    # Same model, slot capacity, read guard, histories, weight checks and loss comparator.
    with live.gpu_lock(live.GPU),t.inference_mode(),patch.object(live,"Bank",Seek),patch.object(live,"BANK",SEEK):
        live.run("seekable")
