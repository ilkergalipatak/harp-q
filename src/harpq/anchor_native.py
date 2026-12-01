"""Direct HQRA stage reader. One aligned read buffer, caller-owned compact destination."""
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor,wait
import os
import stat
import numpy as np
from .anchor_packets import HDR,frame_size,length,unframe
from .integrity import crc32c


class CompactReader:
    frame_size=staticmethod(frame_size)
    length=staticmethod(length)
    unframe=staticmethod(unframe)

    @staticmethod
    def frame_name(logical):
        return logical

    def __init__(self, root, index, *, direct=True, checksum=crc32c, auth_workers=1):
        if type(auth_workers)!=int or auth_workers not in (1,4):raise ValueError('auth_workers must be 1 or 4')
        if direct and not hasattr(os,'O_DIRECT'):raise RuntimeError('O_DIRECT unavailable on this platform')
        largest=payload=0
        for n,m in index.items():
            rows,c=m['shape']
            if (not n or not n.isascii() or not all(k.isalnum() or k in '._' for k in n)
                    or n in ('.','..') or rows<=0 or rows%128 or len(m['sha'])!=4
                    or m['size']!=[rows//128*self.frame_size(c,i) for i in range(4)]):
                raise ValueError('invalid stage manifest entry')
            largest=max(largest,*m['size']);payload=max(payload,sum(rows//128*self.length(c,i) for i in range(4)))
        if not largest:raise ValueError('empty manifest')
        mem=np.empty(largest+4095,dtype='u1')
        at=(-mem.ctypes.data)%4096
        self.raw=mem[at:at+largest]
        self.root,self.index,self.direct,self.checksum=root,index,direct,checksum
        self.max_payload=payload
        self.receipts={}
        self.workers=auth_workers;self.pool=None

    def close(self):
        if self.pool is not None:self.pool.shutdown(wait=True);self.pool=None

    def _check_frames(self,raw,F,links):
        # links are per-position digests of complete frames in the manifest-verified
        # stage. Never use this path to admit new frames. The raw buffer has one owner.
        def check_slice(lo,hi):
            return all(sha256(raw[j*F:(j+1)*F]).digest()==links[j] for j in range(lo,hi))
        n=len(links);w=min(n,self.workers)
        if w==1:return check_slice(0,n)
        if self.pool is None:self.pool=ThreadPoolExecutor(max_workers=self.workers-1)
        jobs=[]
        try:
            for k in range(1,w):
                jobs.append(self.pool.submit(check_slice,n*k//w,n*(k+1)//w))
            ok=check_slice(0,n//w)
        finally:
            # Even on corruption or partial submission, the next load may not overwrite
            # self.raw while any worker is still reading it.
            wait(jobs)
        return ok and all(f.result() for f in jobs)

    def load(self,name,depth,out,*,before_write=None):
        return self._read_range(name,0,depth,out,None,before_write)

    def _read_range(self,name,start,depth,out,parents,before_write=None):
        # Internal continuation only: caller owns an admitted payload and its
        # per-stripe predecessor digests. Public load always starts at base.
        m=self.index[name];rows,c=m['shape'];stripes=rows//128
        if (type(depth)!=int or depth not in range(1,5) or start not in range(depth) or
                (parents is None)!=(start==0) or (parents is not None and len(parents)!=stripes) or
                out.ndim!=1 or out.dtype!=np.uint8 or
                not out.flags.c_contiguous or not out.flags.writeable or
                len(out)<sum(stripes*self.length(c,i) for i in range(start,depth))):
            raise ValueError('invalid output buffer or prefix')
        total=offset=0;used=start;physical=self.frame_name(name)
        for i in range(start,depth):
            flags=os.O_RDONLY|os.O_NOFOLLOW|(getattr(os,'O_DIRECT',0) if self.direct else 0)
            try:fd=os.open(self.root/f'{physical}.{i}',flags)
            except FileNotFoundError:
                if i==0:raise
                break
            size=m['size'][i];raw=memoryview(self.raw)[:size]
            with os.fdopen(fd,'rb',buffering=0) as f:
                s=os.fstat(f.fileno())
                if not stat.S_ISREG(s.st_mode) or s.st_size!=size or f.readinto(raw)!=size:
                    raise ValueError('unexpected stage length or short direct read')
            F,B=self.frame_size(c,i),self.length(c,i)
            key=(name,i,m['sha'][i])
            if self.workers>1 and key in self.receipts:
                if not self._check_frames(raw.toreadonly(),F,self.receipts[key]):
                    raise ValueError('stage frame no longer matches admitted digest')
            elif sha256(raw).hexdigest()!=m['sha'][i]:raise ValueError('stage file no longer matches manifest')
            if key not in self.receipts:
                # Admit CRC, identity, padding and ancestry once. Subsequent identical
                # byte strings are SHA-verified on every read, never trusted by inode.
                links=[]
                for j in range(stripes):
                    blob=bytes(raw[j*F:(j+1)*F])
                    self.unframe(blob,physical,j*128,c,i,bytes(32) if parents is None else parents[j],self.checksum)
                    links.append(sha256(blob).digest())
                self.receipts[key]=links
            parents=self.receipts[key]
            body=np.ndarray((stripes,B),dtype='u1',buffer=raw,offset=HDR.size,strides=(F,1))
            end=offset+stripes*B
            # All preceding work uses self.raw, never the DMA-owned destination.
            if i==start and before_write is not None:before_write()
            out[offset:end].reshape(stripes,B)[:]=body
            offset=end;total+=size;used+=1
        return used,total,offset
