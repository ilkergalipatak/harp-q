"""Experimental HQGC0001: naturally aligned expert components; sealed out-of-band stage chain."""
from hashlib import sha256
from itertools import accumulate
import os
import stat
import struct
import numpy as np
from .granite_rtn_wire import length

MAGIC='HQGC0001'


def lengths(stage):
    return tuple(8*length(cols,stage) for cols in (1024,512))


def arena():
    raw=np.empty(sum(sum(lengths(i)) for i in range(4))+4095,'u1')
    return raw[(-raw.ctypes.data)%4096:]


def link(layer,expert,i,crc,parent,h):
    if not (0<=layer<24 and 0<=expert<32 and 0<=i<4):raise ValueError('expert or stage outside bank')
    return sha256(MAGIC.encode()+struct.pack('<7I',layer,expert,i,*lengths(i),crc,1)
                  +bytes.fromhex(parent)+bytes.fromhex(h)).hexdigest()


def describe(layer,expert,parts,checksum):
    if len(parts)!=4:raise ValueError('incomplete export')
    records=[];parent='00'*32
    for i,data in enumerate(parts):
        if len(data)!=sum(lengths(i)):raise ValueError('stage extent mismatch')
        h=sha256(data).hexdigest();crc=checksum(data);digest=link(layer,expert,i,crc,parent,h)
        records.append(dict(parent=parent,sha=h,crc=crc,link=digest));parent=digest
    return records


def read_pair(path,layer,expert,records,depth,buf,checksum,*,direct=True):
    if type(depth)!=int or depth not in range(1,5) or len(records)!=4:raise ValueError('invalid depth/directory')
    ends=list(accumulate(sum(lengths(i)) for i in range(4)));parent='00'*32
    for i,r in enumerate(records):
        if (len(bytes.fromhex(r['sha']))!=32 or r['parent']!=parent or
                r['link']!=link(layer,expert,i,r['crc'],parent,r['sha'])):raise ValueError('invalid dependency')
        parent=r['link']
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|(os.O_DIRECT if direct else 0))
    try:
        info=os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size not in ends:raise ValueError('missing base or partial stage')
        d=min(depth,ends.index(info.st_size)+1);n=ends[d-1];view=buf[:n]
        if (view.ndim!=1 or view.dtype!=np.uint8 or not view.flags.c_contiguous or view.nbytes!=n or
                view.ctypes.data%4096):raise ValueError('invalid aligned arena')
        if direct:count=os.preadv(fd,[view],0)
        else:
            data=os.pread(fd,n,0);count=len(data);view[:count]=np.frombuffer(data,'u1')
        if count!=n:raise ValueError('short expert read')
        offset=0
        for r,end in zip(records[:d],ends[:d],strict=True):
            data=view[offset:end].tobytes()
            if sha256(data).hexdigest()!=r['sha'] or checksum(data)!=r['crc']:raise ValueError('corrupt stage')
            offset=end
        return d,n,view
    finally:os.close(fd)
