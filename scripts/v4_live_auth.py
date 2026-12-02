"""Verify exactly the ring's completed frames. Never publish a partially checked batch."""
import ctypes as ct
from hashlib import sha256
import numpy as np
from harpq.channel_bands import LEAF
from harpq.integrity import sha256_file
from harpq.v4_frame_store import PAYLOAD
from harpq.v4_prefix import HEAD,BOOK
from harpq.v4_role_auth import layout

LIB='5026e4bf114b6cbc4e801f4ee08d0fe068c44bda7a3ea9b2c27a4b1d7e15969c'


class Auth:
    def __init__(self,lib,workers):
        if sha256_file(lib)!=LIB or workers not in (1,4):raise ValueError('wrong batch validator')
        self.fn=ct.CDLL(str(lib)).hq_v4_validate;p=ct.c_void_p;z=ct.c_size_t;i=ct.c_int
        self.fn.argtypes=[p,z,p,i,p,z,ct.c_char_p,ct.c_char_p,i,i];self.fn.restype=i
        self.workers=workers;self.book=bytes.fromhex(BOOK);self.meta={};self.log=[]

    def bind(self,n,roots,pages,up):
        if n not in self.meta:
            if len(roots)!=112 or len(pages)!=112:raise ValueError('wrong bank geometry')
            pin=np.zeros((112,3,32),'u1')
            for k,(root,p) in enumerate(zip(roots,pages,strict=True)):
                if not up and root.hex()!=p[0]:raise ValueError('wrong down parent')
                pin[k,0]=np.frombuffer(root,'u1')
                for t,j in enumerate([2] if up else [3,4],1):pin[k,t]=np.frombuffer(bytes.fromhex(p[j]),'u1')
            self.meta[n]=(sha256(n.encode()).digest(),pin)
        return self.meta[n]

    def validate(self,buf,physical,pin,name,up):
        return self.fn(buf.ctypes.data,buf.nbytes,physical.ctypes.data,len(physical),pin.ctypes.data,pin.nbytes,
                       name,self.book,int(up),self.workers)

    def pack(self,e,n,i,up,ids,tags):
        q=e.ring;s=e.store
        if q.error or q.retry:
            self.log.append(None);return None
        name,pin=self.bind(n,e.reader.roots[n],e.cat[str(i)]['pages'],up)
        keys,k,t,source,physical=layout(i,up,ids,s.valid,q.pending)
        nr=len(physical);buf=np.frombuffer(q.slab,'u1',count=nr*LEAF).reshape(nr,LEAF)
        if nr:
            rc=self.validate(buf,physical,pin,name,up)
            if rc<0:raise ValueError('invalid native frame geometry')
            if rc:
                self.log.append(None);return None
        slots=s.slots[keys];cached=source<0
        if (slots[cached]<0).any():raise ValueError('hit without slot')
        # Private admitted frames are immutable; verify their ancestry without rehashing.
        if not np.array_equal(s.frames[slots[cached],84:116],pin[k[cached],t[cached]]):
            raise ValueError('wrong cached ancestor')
        # Only now may a slot or compute buffer be changed. q.slab is single-owner
        # and cannot be reused until pack returns and all terms have been copied.
        view=e.host_stage[:len(keys)*PAYLOAD].reshape(-1,PAYLOAD)
        for h,(sl,src) in enumerate(zip(slots,source,strict=True)):
            raw=s.frames[sl] if src<0 else buf[src]
            if src>=0 and sl>=0:s.frames[sl]=raw
            view[h]=raw[HEAD.size:HEAD.size+PAYLOAD]
        s.valid[keys[slots>=0]]=True;q.pending.clear()
        tags[t,k]=np.arange(len(keys));self.log.append(nr)
        return tags,len(keys)*PAYLOAD,len(keys)-nr,nr*LEAF,[]
