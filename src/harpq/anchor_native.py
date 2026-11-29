"""Direct HQRA stage reader. One aligned read buffer, caller-owned compact destination."""
from hashlib import sha256
import os
import stat
import numpy as np
from .anchor_packets import HDR,frame_size,length,unframe
from .integrity import crc32c


class CompactReader:
    def __init__(self, root, index, *, direct=True, checksum=crc32c):
        if direct and not hasattr(os,'O_DIRECT'):raise RuntimeError('O_DIRECT unavailable on this platform')
        largest=payload=0
        for n,m in index.items():
            rows,c=m['shape']
            if (not n or not n.isascii() or not all(k.isalnum() or k in '._' for k in n)
                    or n in ('.','..') or rows<=0 or rows%128 or len(m['sha'])!=4
                    or m['size']!=[rows//128*frame_size(c,i) for i in range(4)]):
                raise ValueError('invalid stage manifest entry')
            largest=max(largest,*m['size']);payload=max(payload,sum(rows//128*length(c,i) for i in range(4)))
        if not largest:raise ValueError('empty manifest')
        mem=np.empty(largest+4095,dtype='u1')
        at=(-mem.ctypes.data)%4096
        self.raw=mem[at:at+largest]
        self.root,self.index,self.direct,self.checksum=root,index,direct,checksum
        self.max_payload=payload
        self.receipts={}

    def load(self,name,depth,out):
        m=self.index[name];rows,c=m['shape'];stripes=rows//128
        if (type(depth)!=int or depth not in range(1,5) or out.ndim!=1 or out.dtype!=np.uint8 or
                not out.flags.c_contiguous or not out.flags.writeable or
                len(out)<sum(stripes*length(c,i) for i in range(depth))):
            raise ValueError('invalid output buffer or prefix')
        total=offset=used=0;parents=None
        for i in range(depth):
            flags=os.O_RDONLY|os.O_NOFOLLOW|(getattr(os,'O_DIRECT',0) if self.direct else 0)
            try:fd=os.open(self.root/f'{name}.{i}',flags)
            except FileNotFoundError:
                if i==0:raise
                break
            size=m['size'][i];raw=memoryview(self.raw)[:size]
            with os.fdopen(fd,'rb',buffering=0) as f:
                s=os.fstat(f.fileno())
                if not stat.S_ISREG(s.st_mode) or s.st_size!=size or f.readinto(raw)!=size:
                    raise ValueError('unexpected stage length or short direct read')
            digest=sha256(raw).hexdigest()
            if digest!=m['sha'][i]:raise ValueError('stage file no longer matches manifest')
            F,B=frame_size(c,i),length(c,i)
            key=(name,i,digest)
            if key not in self.receipts:
                # Admit CRC, identity, padding and ancestry once. Subsequent identical
                # byte strings are SHA-verified on every read, never trusted by inode.
                links=[]
                for j in range(stripes):
                    blob=bytes(raw[j*F:(j+1)*F])
                    unframe(blob,name,j*128,c,i,bytes(32) if parents is None else parents[j],self.checksum)
                    links.append(sha256(blob).digest())
                self.receipts[key]=links
            parents=self.receipts[key]
            body=np.ndarray((stripes,B),dtype='u1',buffer=raw,offset=HDR.size,strides=(F,1))
            end=offset+stripes*B
            out[offset:end].reshape(stripes,B)[:]=body
            offset=end;total+=size;used+=1
        return used,total,offset
