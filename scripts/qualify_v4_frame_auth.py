"""Real WSL io_uring/C++ validation with valid and re-signed malformed frame fixtures."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import numpy as np
from harpq.channel_bands import LEAF
from harpq.mistral_packing import native_checksum
from harpq.v4_frame_store import FrameStore,PAYLOAD
from harpq.v4_prefix import BOOK,HEAD,frame
from replay_channel_bands import DirectGeometryError,ShortExtentError
from v4_live_auth import Auth
from v4_role_ring import RoleRing


def run(a):
    book=bytes.fromhex(BOOK);crc=native_checksum(a.crc);n='model.layers.0.mlp.down_proj'
    roots=[sha256(bytes([k])).digest() for k in range(112)];ids=list(range(60))
    pages=[[r.hex(),'','','',''] for r in roots];frames={}
    # The catalog covers every band, even if this role purchases only a subset.
    for k in range(112):
        p=roots[k]
        for t in (1,2):
            f=frame(n,0,k,t,book,p,bytes([k+t])*PAYLOAD,crc);p=sha256(f).digest()
            pages[k][2+t]=p.hex()
            if k in ids and (t==1 or k<12):frames[4*k+t]=f
    hot=np.zeros(10752,bool);hot[[1,2]]=True;bad=(FileNotFoundError,DirectGeometryError,ShortExtentError)
    with TemporaryDirectory(dir=a.root) as tmp,RoleRing(a.ring) as q:
        path=Path(tmp)/'test.joint'
        with path.open('xb') as f:
            f.truncate(448*LEAF)
            for j,buf in frames.items():f.seek(j*LEAF);f.write(buf)
            f.flush();os.fsync(f.fileno())
        for workers in (1,4):
            auth=Auth(a.lib,workers);s=FrameStore(hot,crc,q.take,bad)
            e=SimpleNamespace(ring=q,store=s,reader=SimpleNamespace(roots={n:roots}),
                cat={'0':{'pages':pages}},host_stage=np.zeros(72*PAYLOAD,'u1'))
            def batch():
                q.prepare(path,s.request_ranges(0,False,ids))
                return auth.pack(e,n,0,False,ids,np.full((2,112),-1,'<i2'))
            cold=batch();expected=b''.join(frames[j][HEAD.size:HEAD.size+PAYLOAD] for j in sorted(frames))
            assert cold[1:]==(72*PAYLOAD,0,72*LEAF,[]) and e.host_stage.tobytes()==expected
            assert batch()[1:]==(72*PAYLOAD,2,70*LEAF,[]) and e.host_stage.tobytes()==expected
            for byte in (0,8,12,16,20,52,84,116,148,HEAD.size,LEAF-1):
                # Bind the *damaged* outer SHA. A vault digest alone must not permit execution.
                s.valid[:]=False;blob=bytearray(frames[2]);blob[byte]^=1
                pages[0][4]=sha256(blob).hexdigest();auth.meta.clear()
                with path.open('r+b',buffering=0) as f:f.seek(2*LEAF);f.write(blob);os.fsync(f.fileno())
                assert batch() is None and not s.valid.any() and q.pending
                parts,c,h,err=s.fetch(path,0,0,'down',2,n,roots[0],pages[0])
                assert len(parts)==1 and (c,h,err)==(2*LEAF,0,'invalid')
                for off,z in list(q.pending):q.take(path,off,z,448*LEAF)
            pages[0][4]=sha256(frames[2]).hexdigest()
            with path.open('r+b',buffering=0) as f:f.seek(2*LEAF);f.write(frames[2]);os.fsync(f.fileno())
    print('PASS: 1/4 workers, 72 paid leaves, identical payload; eleven rebound corruptions each retain preceding stage')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('lib','ring','crc','root'):p.add_argument(k,type=Path)
    if not __debug__:raise RuntimeError('qualification requires assertions')
    run(p.parse_args())
