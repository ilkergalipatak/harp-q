"""Exercise the real coupled/terminal files; corrupt only process-private scratch."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
from harpq.integrity import sha256_file as H
from lanecat import catalog
from run_lane_auth_clock import GroupAuth
from terminal_ticket import Stamp,Ticket,group_seals,read_lease


def cases():
    p=Path(os.environ['P']);meta,_=catalog(p)
    for name in ('mid.idx','tail.idx'):assert H(p/name)==meta['files'][name][1]
    mid,tail=[(p/name).read_bytes() for name in ('mid.idx','tail.idx')]
    lib=Path(os.environ['GQ'])/'lane.so'
    assert H(lib)=='fc7a9dfd1f6b533ec34eeb5ebec9712ba188e6127982af53856e53e2e0860f3e'
    auth=GroupAuth(lib,2,C.CDLL(os.environ['C']).hq_crc32c,C.CDLL('libcrypto.so.3').SHA256)
    answer={}
    expected=dict(healthy=None,short='short terminal extent',
                  corrupt='packet group failed extent, CRC, SHA or dependency check',
                  parent='terminal parent digest mismatch',stale='wrong terminal generation or duplicate join',
                  clone='unverified terminal payload or identity',release='wrong terminal release',
                  occupied='terminal slot unavailable')
    with ExitStack() as ctx:
        fd=[]
        for path in (Path(os.environ['TWIN'])/'coupled.pack',p/'tail.pack'):
            fd.append(os.open(path,os.O_DIRECT|os.O_RDONLY|os.O_NOFOLLOW));ctx.callback(os.close,fd[-1])
        buf=[ctx.enter_context(mmap.mmap(-1,n)) for n in (2621440,1114112,983040)]
        pool=ctx.enter_context(ThreadPoolExecutor(1))
        for early in (False,True):
            for case,error in expected.items():
                published=[];message=None
                def verify(v,r):
                    if case=='corrupt':v[-1]^=1
                    auth.verify(2,v,mid,tail,r)
                def read(key):
                    def disk(f,vs,pos):
                        return os.preadv(f,vs,os.fstat(f).st_size if case=='short' else pos)
                    k,b=read_lease(key,fd[1],buf[2],disk,verify)
                    if case=='clone':
                        copy=memoryview(bytes(b));b.release();return k,copy
                    return k,b
                q=Ticket(pool.submit,read,early,storage=buf[2])
                try:
                    assert os.preadv(fd[0],buf[:2],0)==3735552
                    for s in (0,1):auth.verify(s,buf[s],mid,tail,0)
                    it=tail
                    if case=='parent':
                        bad=bytearray(tail);bad[36]^=1;it=bytes(bad)
                    k=Stamp(1,0,0,0,983040,group_seals(mid,it,0));q.open(k)
                    if case=='occupied':q.open(k)
                    body=q.join(replace(k,epoch=0) if case=='stale' else k)
                    digest=sha256(body).hexdigest()
                    q.release(replace(k,row=8) if case=='release' else k);q.idle()
                    published.append(digest)
                except (ValueError,OSError) as exc:message=str(exc)
                finally:q.abort()
                assert q.key is q.body is q.future is None
                assert message==error and len(published)==int(case=='healthy'),(case,message)
                answer[f'{int(early)}.{case}']=dict(error=message,published=published)
    assert answer['0.healthy']==answer['1.healthy']
    return answer


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps(cases(),sort_keys=True))
