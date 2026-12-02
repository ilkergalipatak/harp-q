"""Demand-fill complete authenticated V4 frames in a private, immutable-bank cache."""
from hashlib import sha256
import numpy as np
from .channel_bands import LEAF
from .v4_prefix import BOOK,HEAD,open_frame
from .v4_residual_cache import KEYS

BOOK_BYTES=bytes.fromhex(BOOK)
PAYLOAD=34*4096


class FrameStore:
    def __init__(self,hot,crc,read_extent,unavailable):
        if hot.dtype!=bool or hot.shape!=(KEYS,):raise ValueError('wrong resident key map')
        self.slots=np.full(KEYS,-1,'i2');self.slots[hot]=np.arange(hot.sum(),dtype='i2')
        self.valid=np.zeros(KEYS,bool)
        self.frames=np.empty((int(hot.sum()),LEAF),'u1');self.frames.fill(0)
        self.crc=crc;self.read_extent=read_extent;self.unavailable=unavailable

    def request_ranges(self,i,up,ids):
        """The current role only; ranks determine depth, cache state determines extents."""
        if (not 0<=i<32 or len(ids)!=(20 if up else 60) or len(set(ids))!=len(ids)
                or min(ids)<0 or max(ids)>=112):raise ValueError('wrong live V4 role')
        j=int(not up);out=[]
        for rank,k in sorted(enumerate(ids),key=lambda item:item[1]):
            first=(112*i+k)*3+j
            miss=[t for t in range(1+int(not up and rank<12)) if not self.valid[first+t]]
            if miss:out.append(((4*k+j+miss[0])*LEAF,len(miss)*LEAF))
        return out

    def fetch(self,path,i,k,role,depth,n,parent,page):
        up=role=='up';j=0 if up else 1;first=(112*i+k)*3+j
        if depth not in ((1,) if up else (1,2)):raise ValueError('bad paid prefix')
        if not up and parent.hex()!=page[0]:raise ValueError('wrong parent column')
        need=[t for t in range(depth) if not self.valid[first+t]]
        read=0;hits=0;raw=b'';terms=[];fault=None
        if need:
            try:
                off=(4*k+j+need[0])*LEAF
                raw,read=self.read_extent(path,off,len(need)*LEAF,448*LEAF)
            except self.unavailable:
                fault='unavailable'
        for t in range(depth):
            key=first+t;slot=self.slots[key];pin=page[2+j+t]
            if self.valid[key]:
                # Immutable per-session private frame, validated on fill; root must still be identical.
                hdr=HEAD.unpack_from(self.frames[slot]);hits+=1
                if hdr[6]!=parent:raise ValueError('wrong cache ancestor')
                body=self.frames[slot,HEAD.size:HEAD.size+PAYLOAD]
            else:
                start=(t-need[0])*LEAF;f=raw[start:start+LEAF]
                if len(f)!=LEAF or sha256(f).hexdigest()!=pin:
                    fault=fault or 'invalid';break
                try:body=np.frombuffer(open_frame(f,n,128*k if up else 0,0 if up else k,t+1,BOOK_BYTES,parent,PAYLOAD,self.crc),'u1')
                except ValueError:
                    fault='invalid';break
                if slot>=0:
                    self.frames[slot]=np.frombuffer(f,'u1');self.valid[key]=True
            terms.append(body);parent=bytes.fromhex(pin)
        return terms,read,hits,fault
