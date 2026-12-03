"""Request-local direct reader; only host-retained weights are four charged child frames."""
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path

import numpy as np
from anchor_graph import expected_io
from anchor_codec.packet_anchor import gpu_blocks,SOURCE


CAT='266d0afa425c59debc01dd3840ea3927b0cf64c217383b9909aafb0fb739da79'
PLAN='ac1e28cd2550c2cc656e1da7e7e50afca970fbbae1b02d8d79170c9860b208c6'
KEEP=(1,3,7,11)
RAM=848<<10


class Source:
    def __init__(self,root,arm,stack):
        data=(root/'children.json').read_bytes();assert sha256(data).hexdigest()==PLAN
        self.mask=sum(json.loads(data)['pairs'],[]);self.arm=arm;self.cache={};self.call=0
        assert [i for i,b in enumerate(self.mask) if not b]==[5,9,13,39]
        self.buf=stack.enter_context(mmap.mmap(-1,512<<10))
        self.fd=[]
        for path in ('catalog.4k','anchor/base.pack','anchor/low.pack'):
            fd=os.open(root/path,os.O_RDONLY|os.O_DIRECT);stack.callback(os.close,fd)
            assert fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT
            self.fd.append(fd)

    def fill(self,shared):
        j=self.call;want,ops,hits,full=expected_io(self.arm,j)
        cap=(45 if self.arm=='full' and j==0 else 30)<<20
        result=dict(read=0,ops=0,hits=0,hit_bytes=0,call=j,full=full)
        def take(s,off,n):
            assert n%4096==off%4096==0 and 0<n<=len(self.buf) and result['read']+n<=cap
            with memoryview(self.buf)[:n] as v:
                count=os.preadv(self.fd[s],[v],off)
                if count!=n:raise OSError('short direct read')
                result['read']+=n;result['ops']+=1
                return bytes(v)
        catalog=take(0,0,12288)
        assert sha256(catalog[:11029]).hexdigest()==CAT and not any(catalog[11029:])
        entries=json.loads(catalog[:11029])['rows']
        dest=np.frombuffer(shared,dtype='u1',count=33030144).reshape(4096,56,144)
        assert set(self.cache)==(set(KEEP) if j else set())
        for k,pair in enumerate(entries):
            blocks=[]
            for s in range(2 if full or self.mask[k] else 1):
                off,n,h=pair[s]
                if s and k in self.cache:
                    val=self.cache[k];assert len(val)==n
                    result['hits']+=1;result['hit_bytes']+=n
                else:
                    val=take(s+1,off,n)
                assert sha256(val).hexdigest()==h
                if s and not j and k in KEEP:
                    assert n==217088 and k not in self.cache;self.cache[k]=val
                blocks.append(val)
            i,side=divmod(k,2)
            sl=slice(30,56) if side else slice(0,30)
            dest[128*i:128*(i+1),sl]=gpu_blocks(blocks[0],blocks[1] if len(blocks)==2 else None,k).reshape(128,-1,144)
        assert len(entries)==64 and set(self.cache)==set(KEEP) and sum(map(len,self.cache.values()))==RAM
        assert (result['read'],result['ops'],result['hits'],result['hit_bytes'])==(want,ops,hits,217088*hits)
        result.update(cap=cap,retained=RAM,wire=sha256(dest).hexdigest())
        if full:assert result['wire']==SOURCE
        self.call+=1
        return dest,result
