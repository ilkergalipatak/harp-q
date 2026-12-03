"""Exclusive read-only O_DIRECT bank. Only the live packed endpoint can enter the cache."""
import fcntl
from hashlib import sha256
import mmap
import os
from pathlib import Path

import torch as t
from build_middle_physical import CENSUS, DISK, FRONT, PLAN, read
from gate_wire import ZERO,checked,decode_mid,decode_parent,decode_static,open_frame
from middle_language import table
from physical_gate_index import parse_index
from price_anchor_parent import Rans
from screen_middle_purchase import calibration,expand

BANK="d7dfddcf424315deab74b6c5c93864b8e502cbb5066a2548ea21ff9653b3762d"


def device(b):
    # Own the exact bytes sent to the device; never retain a view of the read ring.
    return t.frombuffer(bytearray(b),dtype=t.uint8).cuda()


def native_even(v, flags, high):
    raw=v.reshape(-1,144);meta=raw[:,:16]
    a,b,c=meta[:,4:8],meta[:,8:12],meta[:,12:16]
    scale=t.cat((a&63,(c&15)|((a>>2)&48)),1)
    minimum=t.cat((b&63,(c>>4)|((b>>2)&48)),1)
    step=meta[:,:2].contiguous().view(t.float16).float()*scale
    off=meta[:,2:4].contiguous().view(t.float16).float()*minimum
    q=raw[:,16:].reshape(-1,4,32);q=t.stack((q&15,q>>4),2).reshape(16,128,4096)
    if not high:q=t.where(flags,q,(q&14).float()+.5)
    return (step[:,:,None]*q.reshape(-1,8,32)-off[:,:,None]).reshape(16,128,4096)


class Bank:
    def __init__(self,arm):
        assert arm in ("split","flat")
        self.arm=arm;root=Path(arm)
        self.rows=read("../../census.json",CENSUS)["records"]
        self.mask=table("dual",read("../budget.json",PLAN)).ravel()
        self.eligible=set(read("../../frontier.json",FRONT)["static_high_groups"])
        assert self.mask.sum()==217 and not self.mask[154]
        self.disk=read("../disk.json",DISK)["dual"]
        files=read("banks.json",BANK)[arm]["files"]
        self.idxsize,_,self.pin=files["index.bin"]
        self.fd={};self.size={}
        for name,(n,_,_) in files.items():
            s=-1 if name=="index.bin" else int(name.split(".")[0])
            fd=os.open(root/name,os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT)
            assert os.fstat(fd).st_size==n and fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT
            self.fd[s]=fd
            if s!=-1:self.size[s]=n
        self.buf=mmap.mmap(-1,max(max(r["lengths"]) for r in self.rows))
        self.codec=Rans(Path("rans.so"))
        self.cent,self.flag=calibration(Path(os.environ["P"]))
        self.mu=t.from_numpy(self.cent.copy()).cuda();self.flags=t.from_numpy(self.flag.copy()).cuda()
        self.cache={};self.trace=[];self.hits=[];self.j=-1;self.paid=0

    def io(self,k,s,offset,n):
        with memoryview(self.buf)[:n] as v:
            actual=os.preadv(self.fd[s],[v],offset)
            if actual!=n:raise OSError("short aligned bank read")
            self.trace.append((self.j,k,s,offset,actual));self.paid+=actual
            return bytes(v)

    def start(self,j):
        assert j==self.j+1
        self.j=j
        if j==7:self.cache.clear()
        if not 4<=j<=6: assert not self.cache
        raw=self.io(-1,-1,0,self.idxsize);assert sha256(raw).hexdigest()==self.pin
        self.index=parse_index(raw,self.size)

    def body(self,k,s,dep):
        o,n,wire_id=self.index[k,s];buf=self.io(k,s,o,n)
        assert sha256(buf).digest()==wire_id
        stage=0 if s==4 else s
        payload,length,digest=open_frame(k,stage,buf,dep)
        assert digest.hex()==self.rows[k]["raw"][stage]
        return payload,length,digest,wire_id

    def get(self,k):
        j=self.j;high=3<=j<=6 or bool(self.mask[k]);i=k//14;odd=i%2
        mu=self.mu[i];flags=self.flags[i]
        if self.arm=="flat":
            s=4 if k==154 and not high else 3
            if k in self.cache:
                assert 4<=j<=6 and k in self.eligible and s==3
                v=self.cache[k];self.hits.append((j,k,s,v.nbytes))
            else:
                b,n,h,_=self.body(k,s,ZERO)
                raw=decode_parent(b,self.codec) if s==4 else decode_static(b,k,self.flag[i],self.codec)
                v=device(checked(raw,n,h))
                if j==3 and k in self.eligible:self.cache[k]=v
            if s==4:return expand(v,mu,flags)
            if odd:return expand(v[:2621440],mu,flags,v[2621440:] if high else None)
            return native_even(v,flags,high)
        b,n,h,parent=self.body(k,0,ZERO);p=checked(decode_parent(b,self.codec),n,h)
        dp=device(p);m=None;y=None
        if not odd or high:
            b,n,h,middle=self.body(k,1,parent);m=device(checked(decode_mid(b,p,self.codec),n,h))
        if not odd and high:
            if k in self.cache:
                assert 4<=j<=6
                dep,y=self.cache[k];assert dep==middle
                self.hits.append((j,k,2,y.nbytes))
            else:
                b,n,h,_=self.body(k,2,middle);assert b[:1]==b"\0";y=device(checked(b[1:],n,h))
                if j==3:self.cache[k]=middle,y
        return expand(dp,mu,flags,m,y)

    def held(self):
        return sum((v[1] if self.arm=="split" else v).nbytes for v in self.cache.values())

    def close(self):
        self.buf.close()
        for fd in self.fd.values():os.close(fd)
