"""Run original native proofs on real O_DIRECT extents, injecting faults only into RAM/key."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import mmap
import os
from pathlib import Path
from lanecat import catalog
from harpq.integrity import sha256_file as H
from middle_ticket import MiddleTicket
from run_lane_auth_clock import GroupAuth


def cases():
    p=Path(os.environ['P']);meta,_=catalog(p);idx=[]
    for name in ('mid.idx','tail.idx'):
        assert H(p/name)==meta['files'][name][1];idx.append((p/name).read_bytes())
    lib=Path(os.environ['GQ'])/'lane.so';assert H(lib)=='fc7a9dfd1f6b533ec34eeb5ebec9712ba188e6127982af53856e53e2e0860f3e'
    auth=GroupAuth(lib,2,C.CDLL(os.environ['C']).hq_crc32c,C.CDLL('libcrypto.so.3').SHA256)
    out={}
    for early in (False,True):
        for case in ('healthy','short','base','middle','stale','substitute'):
            verified=[];published=[];errors=[]
            with ExitStack() as ctx:
                fd=os.open(Path(os.environ['TWIN'])/'coupled.pack',os.O_DIRECT|os.O_RDONLY|os.O_NOFOLLOW)
                ctx.callback(os.close,fd);buf=[ctx.enter_context(mmap.mmap(-1,n)) for n in (2621440,1114112)]
                pool=ctx.enter_context(ThreadPoolExecutor(1))
                def verify(key,b):
                    auth.verify(1,b,*idx,key[1]);verified.append(key[1])
                t=MiddleTicket(pool.submit,verify,early)
                try:
                    n=os.preadv(fd,buf,os.fstat(fd).st_size if case=='short' else 0)
                    if n!=3735552:raise OSError('short')
                    if case=='base':buf[0][-1]^=1
                    auth.verify(0,buf[0],*idx,0)
                    if case=='middle':buf[1][-1]^=1
                    k=(0,0,0,0,1);t.open(k,buf[1])
                    t.take((1,0,0,448,1) if case=='stale' else k,buf[0] if case=='substitute' else buf[1])
                    published.append(HBuffer(bytearray(buf[1])))
                    t.boundary()
                except (OSError,ValueError) as exc:errors.append(str(exc))
                finally:t.abort()
                assert t.live is t.future is None
            wanted={'healthy':[],'short':['short'],'stale':['stale or substituted middle proof'],
                    'substitute':['stale or substituted middle proof']}
            assert errors==wanted.get(case,['packet group failed extent, CRC, SHA or dependency check'])
            assert len(published)==int(case=='healthy') and len(verified)==int(case=='healthy' or early and case in ('stale','substitute'))
            out[f'{int(early)}.{case}']=dict(bytes=n,verified=verified,published=published,errors=errors)
    assert out['0.healthy']==out['1.healthy']
    return out


def HBuffer(raw):
    from hashlib import sha256
    return sha256(raw).hexdigest()


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps(cases(),sort_keys=True))
