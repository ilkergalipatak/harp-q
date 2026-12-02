"""Exercise the exact opt-in Engine.pack_role and fallback, without CUDA or model weights."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType,SimpleNamespace
import numpy as np
from audit_live_funded import check
from harpq.channel_bands import LEAF
from harpq.mistral_packing import native_checksum
from harpq.v4_frame_store import FrameStore,PAYLOAD
from harpq.v4_prefix import BOOK,frame
from live_v4_reuse import Engine
from replay_channel_bands import DirectGeometryError,ShortExtentError
from v4_ready_role import CompletingRing,install

def run(d,crc):
    crc=native_checksum(crc);book=bytes.fromhex(BOOK);n='model.layers.0.mlp.down_proj'
    roots=[sha256(bytes([k])).digest() for k in range(112)]
    pages=[];frames={}; hot=np.zeros(10752,bool);hot[1:3]=True
    for k,root in enumerate(roots):
        row=[root.hex(),'',''];parent=root
        for t in (1,2):
            b=frame(n,0,k,t,book,parent,bytes([k+t])*PAYLOAD,crc)
            parent=sha256(b).digest();row.append(parent.hex())
            if k<60 and (t==1 or k<12):frames[4*k+t]=b
        pages.append(row)
    wd=d/'completion-replay-v1'
    with TemporaryDirectory(dir=wd) as tmp,CompletingRing(wd/'ready.so') as ring:
        bank=Path(tmp);p=bank/'L00.joint'
        s=FrameStore(hot,crc,ring.take,(FileNotFoundError,DirectGeometryError,ShortExtentError))
        e=SimpleNamespace(bank=bank,ring=ring,store=s,reader=SimpleNamespace(roots={n:roots}),
                          cat={'0':{'pages':pages}},host_stage=np.zeros(72*PAYLOAD,'u1'))
        e.pack_role=MethodType(Engine.pack_role,e);install(e,d/'v4-frame-auth.so')
        def test(count,hits,charge,fault,valid):
            tags,size,h,bill,f=e.pack_role(n,0,False,list(range(60)))
            check((size,h,bill,int(s.valid.sum()))==(count*PAYLOAD,hits,charge,valid),'wrong paid fallback')
            check((f==[] if fault is None else bool(f) and all(v[1]==fault for v in f))
                  and not ring.pending and ring.ticket is None and ring.binding is None,'undrained proof')
            for t,k in zip(*np.where(tags>=0),strict=True):
                ix=int(tags[t,k]);view=e.host_stage[ix*PAYLOAD:(ix+1)*PAYLOAD]
                check(np.all(view==k+t+1),'wrong staged bytes')
        test(0,0,0,'unavailable',0)
        with p.open('x+b',buffering=0) as f:
            f.truncate(448*LEAF)
            for j,b in frames.items():f.seek(j*LEAF);f.write(b)
            os.fsync(f.fileno());test(72,0,72*LEAF,None,2);test(72,2,70*LEAF,None,2)
            for stage,byte in ((1,84),(2,84),(2,116),(2,148),(2,LEAF-1)):
                s.valid[:]=False;blob=bytearray(frames[stage]);blob[byte]^=1
                pages[0][stage+2]=sha256(blob).hexdigest();e.auth.meta.clear()
                f.seek(stage*LEAF);f.write(blob);os.fsync(f.fileno())
                test(70+(stage-1),0,72*LEAF,'invalid',stage-1)
                f.seek(stage*LEAF);f.write(frames[stage]);os.fsync(f.fileno())
                pages[0][stage+2]=sha256(frames[stage]).hexdigest();e.auth.meta.clear()
            s.valid[:]=False;test(72,0,72*LEAF,None,2)
            f.truncate(2*LEAF);os.fsync(f.fileno());test(2,2,0,'unavailable',2)
    print('PASS: real live pack; missing, authenticated fills/hits, wrong ancestor, invalid base-child, damaged body/padding, repair, truncation')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);p.add_argument('crc',type=Path)
    a=p.parse_args();run(a.d,a.crc)
