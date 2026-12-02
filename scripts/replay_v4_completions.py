"""WSL storage-only service on the exact authenticated misses of an earlier live decode."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
import numpy as np
from audit_live_funded import check
from audit_v4_hot_path import expected
from audit_v4_service_profile import PINS
from audit_v4_reuse_physical import HOT
from budget_scope import cgroup,read_bytes,save
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.mc1_band_uring import Ring
from harpq.mistral_packing import native_checksum
from harpq.v4_completion_replay import check_role
from harpq.v4_frame_store import FrameStore,PAYLOAD
from harpq.v4_prefix import BOOK,HEAD,frame,column_body
from v4_live_auth import Auth

BUILD='32eb760b30458e30ce9f21513ecafedcb26922a3fb51fbbcc7ccb7fc2627ed86'
MODES=('stock','barrier','ready')


class Service(Ring):
    def __init__(self,lib):
        check(sha256_file(lib)==BUILD,'unbound replay binary')
        super().__init__(lib,64)
        self.op=self.lib.hq_v4_completion
        ptr=ct.c_void_p;i=ct.c_int
        self.op.argtypes=self.lib.hq_mbl_ring_read.argtypes+[ptr,ct.c_char_p,ct.c_char_p,i,i,ptr]
        self.slab=mmap.mmap(-1,72*LEAF);self.addr=ct.addressof(ct.c_char.from_buffer(self.slab))
    def run(self,fd,req,name,pins,up,mode):
        n=len(req);size=sum(r[1] for r in req)
        if not n:return 0,[0]*6,[],[0]*3,0
        offs=(ct.c_uint64*n)(*(r[0] for r in req));lens=(ct.c_uint*n)(*(r[1] for r in req))
        bill=(ct.c_uint64*6)();trace=(ct.c_uint64*(3*n))();w=(ct.c_uint64*3)()
        args=(self.handle,fd,offs,lens,n,self.addr,size,bill,trace,pins.ctypes.data,name,bytes.fromhex(BOOK),
              int(up),MODES.index(mode),w)
        start=monotonic_ns();rc=self.op(*args);elapsed=monotonic_ns()-start
        return rc,list(bill),[list(trace[3*k:3*k+3]) for k in range(n)],list(w),elapsed
    def close(self):
        super().close();self.slab.close()


def metadata(bank,auth):
    p=bank/'catalog.json';check(sha256_file(p)==VBANK,'bank pin')
    cat=json.loads(p.read_text())['layers'];bindings={}
    for i in range(32):
        cm=cat[str(i)]
        for up in (True,False):
            role='up' if up else 'down';name=f'model.layers.{i}.mlp.{role}_proj'
            raw=(bank/(name+'.g0')).read_bytes()
            check(len(raw)==cm[role+'_bytes'] and sha256(raw).hexdigest()==cm[role],'base source')
            rows=112 if up else 32;stride=len(raw)//rows;check(rows*stride==len(raw),'base geometry')
            if up:roots=[sha256(raw[j:j+stride]).digest() for j in range(0,len(raw),stride)]
            else:
                h=[sha256() for _ in range(112)]
                for j in range(0,len(raw),stride):
                    b=raw[j+HEAD.size:j+HEAD.size+36*14336]
                    for k,dig in enumerate(h):dig.update(column_body(b,128,14336,k,0))
                roots=[dig.digest() for dig in h]
            bindings[i,up]=auth.bind(name,roots,cm['pages'],up)
    return bindings


def archived(d,row):
    p=d/f'history-r{row}-auth-4-a-4-1/data/result.json'
    check(sha256_file(p)==PINS[row] and sha256_file(d/'reuse-hot.bool')==HOT,'wrong history')
    old=json.loads(p.read_text());return old,expected(old['traces'],np.fromfile(d/'reuse-hot.bool','?'))


def run(d,bank,out,row,mode):
    cg=cgroup(4);old,requests=archived(d,row);lib=out/'ready.so'
    meta=metadata(bank,Auth(d/'v4-frame-auth.so',4));results=[];fds=[]
    try:
        for i in range(32):fds.append(os.open(bank/f'L{i:02d}.joint',os.O_DIRECT|os.O_RDONLY|os.O_NOFOLLOW))
        with Service(lib) as service:
            for pos in range(15,64):
                roles=[];io=read_bytes()
                for j,req in enumerate(requests[pos]):
                    i=j//2;up=j%2==0
                    rc,bill,trace,w,ns=service.run(fds[i],req,*meta[i,up],up,mode)
                    check(rc==0,'invalid extent or proof');check_role(req,bill,trace,w,mode)
                    digest=sha256(np.asarray(trace,'<u8').tobytes()).hexdigest()
                    check(digest==old['steps'][pos]['ring'][j][1],'different live extent set')
                    roles.append([ns,bill,w,digest])
                guest=read_bytes()-io
                check(guest==sum(rr[1][5] for rr in roles),'unexplained guest reads')
                results.append([pos,guest,roles])
    finally:
        for fd in fds:os.close(fd)
    return dict(row=row,mode=mode,history=PINS[row],bank=VBANK,build=BUILD,scope=cg.name,
        host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text(),positions=results)


def fixtures(d,wd,crc):
    crc=native_checksum(crc);book=bytes.fromhex(BOOK);n='model.layers.0.mlp.down_proj';name=sha256(n.encode()).digest()
    root=sha256(b'fixture root').digest();a=frame(n,0,0,1,book,root,bytes([7])*PAYLOAD,crc)
    child=frame(n,0,0,2,book,sha256(a).digest(),bytes([9])*PAYLOAD,crc)
    # Two extents let a failed task complete alongside a different successful one.
    other=frame(n,0,1,1,book,root,bytes([5])*PAYLOAD,crc)
    pins=np.zeros((112,3,32),'u1')
    for k,vals in enumerate(((root,sha256(a).digest(),sha256(child).digest()),(root,sha256(other).digest()))):
        for t,v in enumerate(vals):pins[k,t]=np.frombuffer(v,'u1')
    req=[[LEAF,2*LEAF,2*LEAF],[5*LEAF,LEAF,LEAF]]
    with TemporaryDirectory(dir=wd) as tmp,Service(wd/'ready.so') as srv:
        p=Path(tmp)/'fault.joint'
        with p.open('x+b',buffering=0) as f:
            f.truncate(448*LEAF);f.seek(LEAF);f.write(a+child);f.seek(5*LEAF);f.write(other);os.fsync(f.fileno())
            fd=os.open(p,os.O_DIRECT|os.O_RDONLY)
            try:
                for mode in MODES:
                    for byte in (None,0,8,12,16,20,52,84,116,148,HEAD.size,LEAF-1,None):
                        blob=bytearray(child)
                        if byte is not None:blob[byte]^=1
                        f.seek(2*LEAF);f.write(blob);os.fsync(f.fileno());pin=sha256(blob).digest()
                        pins[0,2]=np.frombuffer(pin,'u1')
                        rc,bill,trace,w,_=srv.run(fd,req,name,pins,False,mode)
                        check(rc==int(byte is not None),'corruption not detected');check_role(req,bill,trace,w,mode)
                        # Recover using exactly the already-returned slab, including unchanged ancestor.
                        hot=np.zeros(10752,bool);hot[1:3]=True
                        def returned(path,off,size,total):
                            check((path,off,size,total)==(p,LEAF,2*LEAF,448*LEAF),'fallback read changed')
                            return srv.slab[:2*LEAF],size
                        s=FrameStore(hot,crc,returned,());pg=[root.hex(),'','',sha256(a).hexdigest(),pin.hex()]
                        parts,c,h,err=s.fetch(p,0,0,'down',2,n,root,pg)
                        check((len(parts),c,h,err)==(2-int(byte is not None),2*LEAF,0,
                              'invalid' if byte is not None else None),'incorrect prefix recovery')
                        check(parts[0].tobytes()==bytes([7])*PAYLOAD and int(s.valid.sum())==len(parts),'partial cache')
            finally:os.close(fd)
    print('PASS: all 3 modes; 11 rebound child corruptions each; longest valid ancestor, repair, reused slab')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);p.add_argument('wd',type=Path)
    p.add_argument('--crc',type=Path);p.add_argument('--bank',type=Path);p.add_argument('--mode',choices=MODES)
    p.add_argument('--row',type=int,choices=(16,48));p.add_argument('--wave',choices=('a','b'))
    a=p.parse_args()
    if a.crc:fixtures(a.d,a.wd,a.crc)
    else:save(a.wd/f'{a.row}-{a.wave}-{a.mode}.json',run(a.d,a.bank,a.wd,a.row,a.mode))
