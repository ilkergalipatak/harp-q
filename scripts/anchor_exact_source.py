"""No target cache; only three checked O_DIRECT fds and a single aligned read buffer."""
import fcntl
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import numpy as np
from anchor_exact import check_entries
from price_anchor_parent import Rans,restore,SOURCE,pad

INDEX='34fb87784d6530dc86baeec6371eb35e4c9d973d461ba7d77bccb47456824837'
GREEDY_PINS=(
    '0886672e93da4eb55db5e12671d97802cc7bb6262cc7d71c00ae37b30a73fbc8',
    '6a62399199ac1cd5d1ec70e1a104304a53cdf351109ff7f79fb7884607410993',
    '616315bb6924ff1f59c5fc82e6197135f0b34799f3f4c84fa428d35b3a9036cd',
    'a79f648b1cc1e9272d9897ef48fd51c16cb3c7bce96060fd4bdf997aeebeeb73')


def register(allowed,root):
    paths={root/'base.pack',root/'low.pack'}
    if any(p.resolve(strict=True)!=p or not p.is_file() for p in paths):raise ValueError('noncanonical pack path')
    allowed.update(paths)


class ExactSource:
    def __init__(self,root,arm,stack,*,index=INDEX,wire=SOURCE,library=None,buffer=None):
        assert arm=='full';self.call=0
        self.index,self.wire=index,wire
        lib=root/'rans.so' if library is None else library
        assert sha256(lib.read_bytes()).hexdigest()=='0bd05ba2436b0637e10c2019b5ff50602647deb54e1c677c78e4ca087cada8b9'
        self.codec=Rans(lib);self.buf=stack.enter_context(mmap.mmap(-1,512<<10)) if buffer is None else buffer
        self.fd=[]
        for n,size in [('catalog.4k',12288),('base.pack',16646144),('low.pack',14680064)]:
            fd=os.open(root/n,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW);stack.callback(os.close,fd)
            assert fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT and os.fstat(fd).st_size==size
            self.fd.append(fd)

    def fill(self,shared):
        paid=ops=0;cap=30<<20
        def take(s,off,n):
            nonlocal paid,ops
            if off%4096 or n%4096 or not 0<n<=len(self.buf) or paid+n>cap:raise ValueError('bad direct request')
            with memoryview(self.buf)[:n] as v:
                if os.preadv(self.fd[s],[v],off)!=n:raise OSError('short direct read')
                paid+=n;ops+=1;return bytes(v)
        idx=take(0,0,12288);assert sha256(idx).hexdigest()==self.index
        txt=idx.rstrip(b'\x00');assert pad(txt)==idx
        c=json.loads(txt);assert c['source']==self.wire and c['format']=='harpq-parent-conditional-1'
        assert check_entries(c['rows'],len(idx),cap)==(16646144,14680064)
        dest=np.frombuffer(shared,'u1',33030144).reshape(4096,56,144)
        for k,pair in enumerate(c['rows']):
            frames=[]
            for s,(off,n,digest) in enumerate(pair,1):
                f=take(s,off,n);assert sha256(f).hexdigest()==digest;frames.append(f)
            i,side=divmod(k,2);sl=slice(30,56) if side else slice(0,30)
            dest[128*i:128*(i+1),sl]=restore(self.codec,*frames,k,self.wire).reshape(128,-1,144)
        digest=sha256(dest).hexdigest();assert digest==self.wire and (ops,paid)==(129,31338496)
        rec=dict(call=self.call,read=paid,ops=ops,full=True,hits=0,hit_bytes=0,cap=cap,retained=0,wire=digest)
        self.call+=1;return dest,rec
