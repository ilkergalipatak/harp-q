"""WSL/ext4 negative controls for mixed valid, corrupt, cached, missing and truncated leaves."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from harpq.channel_bands import LEAF
from harpq.integrity import crc32c
from harpq.v4_frame_store import FrameStore,PAYLOAD
from harpq.v4_prefix import BOOK,HEAD,frame
from replay_channel_bands import DirectGeometryError,ShortExtentError
from v4_role_ring import RoleRing


def qualify(lib,root):
    book=bytes.fromhex(BOOK);ancestor=bytes(range(32));name='model.layers.0.mlp.down_proj'
    body=b'a'*PAYLOAD
    good=frame(name,0,0,1,book,ancestor,body)
    child=frame(name,0,0,2,book,sha256(good).digest(),body)
    corrupt=child[:HEAD.size]+b'!'+child[HEAD.size+1:]
    hot=np.zeros(10752,bool);hot[1:3]=True;fail=(FileNotFoundError,DirectGeometryError,ShortExtentError)
    with TemporaryDirectory(dir=root) as tmp,RoleRing(lib) as ring:
        p=Path(tmp)/'L00.joint'
        with p.open('xb') as f:
            f.truncate(448*LEAF);f.seek(LEAF);f.write(good+corrupt);f.flush();os.fsync(f.fileno())
        store=FrameStore(hot,crc32c,ring.take,fail)
        def read(path,frames,ranges):
            page=[ancestor.hex(),'','',sha256(good).hexdigest(),sha256(frames).hexdigest()]
            ring.prepare(path,ranges);x,c,h,f=store.fetch(path,0,0,'down',2,name,ancestor,page)
            if ring.pending or any(q.tobytes()!=body for q in x):raise ValueError('unusable validated prefix')
            return len(x),c,h,f
        assert read(p,corrupt,[(LEAF,2*LEAF)])==(1,2*LEAF,0,'invalid')
        assert read(Path(tmp)/'absent',child,[(2*LEAF,LEAF)])==(1,0,1,'unavailable')
        with p.open('r+b') as f:f.truncate(2*LEAF)
        assert read(p,child,[(2*LEAF,LEAF)])==(1,0,1,'unavailable')
        with p.open('r+b') as f:
            f.truncate(448*LEAF);f.seek(2*LEAF);f.write(child);f.flush();os.fsync(f.fileno())
        assert read(p,child,[(2*LEAF,LEAF)])==(2,LEAF,1,None)
        assert read(p,child,[])==(2,0,2,None)
        # Entirely absent optional file on a cold start: the base alone is still executable.
        store=FrameStore(hot,crc32c,ring.take,fail)
        assert read(Path(tmp)/'absent',child,[(LEAF,2*LEAF)])==(0,0,0,'unavailable')
    print('PASS: corrupt child, cached parent, absent/truncated file, repaired prefix, zero-read hit and base-only fallback')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('library',type=Path);p.add_argument('root',type=Path)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('fixture assertions must be enabled')
    qualify(a.library,a.root)
