"""Coalesced immutable HQRG3201 frame fetch; caller supplies hashes from a trusted index."""
from hashlib import sha256
import mmap
import os
import stat
from .anchor_packets import HDR
from .granite_rtn_wire import frame_size,length
from .granite_stripe_route import runs


def fetch(path,cols,stage,rows,pins,*,direct=True):
    ranges=runs(rows)
    if len(pins)!=8 or any(len(p)!=32 for p in pins):raise ValueError("invalid frame digests")
    f=frame_size(cols,stage);body=length(cols,stage)
    found={};bills=[]
    if not ranges:return found,bills
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|(os.O_DIRECT if direct else 0))
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size!=8*f:raise ValueError("invalid bank extent")
        for start,count in ranges:
            off=start*f;n=count*f
            if direct:
                with mmap.mmap(-1,n) as buf:
                    if os.preadv(fd,[buf],off)!=n:raise ValueError("short direct read")
                    raw=buf[:]
            else:
                raw=os.pread(fd,n,off)
                if len(raw)!=n:raise ValueError("short buffered read")
            bills.append((off,n))
            for j in range(count):
                frame=raw[j*f:(j+1)*f];r=start+j
                if sha256(frame).digest()!=pins[r]:raise ValueError("frame differs from sealed source")
                found[r]=frame[HDR.size:HDR.size+body]
    finally:os.close(fd)
    return found,bills
