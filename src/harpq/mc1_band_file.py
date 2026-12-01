"""MBL1 experimental MC1 final-stage sidecar. Existing weight frames are unchanged."""
from hashlib import sha256
from time import perf_counter_ns
import mmap
import os
import stat
from struct import Struct, pack

import numpy as np
from .integrity import crc32c

CAT = Struct('<32sI')
HEADER, DIRECTORY = 4096, 8192
START = HEADER+DIRECTORY


def identity(spec):
    name, rows, cols, depth, parents = spec
    if (not isinstance(name,str) or not name or any(type(v) is not int for v in (rows,cols,depth))
            or not 256 <= rows <= 4096 or rows%256 or not 128 <= cols <= 14336 or cols%128
            or depth not in (3,4) or len(parents)!=depth):
        raise ValueError('invalid band geometry or prefix')
    pins = [bytes.fromhex(v) for v in parents]
    if any(len(p)!=32 for p in pins):
        raise ValueError('invalid source stage identity')
    return (b'MBL1'+pack('<III',rows,cols,depth)+sha256(name.encode()).digest()+b''.join(pins))


def publish(path,spec,last_codes,checksum=crc32c):
    """Source caller must first authenticate the ordinary MC1 stripe chain through depth."""
    ident = identity(spec)
    _, rows, cols, _, _ = spec
    codes = np.asarray(last_codes)
    if codes.dtype != np.uint8 or codes.shape != (rows,cols//4):
        raise ValueError('invalid packed last stage')
    bands = [codes[:,i:i+16].tobytes() for i in range(0,cols//4,16)]
    cat = b''.join(CAT.pack(sha256(b).digest(),checksum(b)) for b in bands).ljust(DIRECTORY,b'\0')
    head = (ident+sha256(cat).digest()).ljust(HEADER,b'\0')
    with path.open('xb') as f:
        f.write(head);f.write(cat)
        for b in bands:f.write(b)
    return sha256(head).hexdigest()


def fetch(path,spec,header_pin,selected,*,direct=False,checksum=crc32c,read_many=None,phase=None):
    """Return authenticated final-stage bodies by band; missing means use the full lower prefix."""
    ident = identity(spec)
    if phase is not None:
        if not isinstance(phase,dict) or phase:raise ValueError('need fresh phase counters')
        phase.update(metadata=0,bodies=0,verify=0)
    _, rows, cols, _, _ = spec
    selections = list(selected)
    if (any(type(i) is not int or not 0<=i<cols//64 for i in selections)
            or len(set(selections)) != len(selections)):
        raise ValueError('invalid band selection')
    ids = sorted(selections)
    if not ids:return {},[]
    flags = os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK
    if direct:
        if not hasattr(os,'O_DIRECT') or not hasattr(os,'preadv'):
            raise RuntimeError('O_DIRECT/preadv required')
        flags |= os.O_DIRECT
    try:
        fd = os.open(path,flags)
    except FileNotFoundError:
        return {},[]
    size = rows*16
    reads = []
    def read(offset,count):
        if phase is not None:tick=perf_counter_ns()
        if direct:
            with mmap.mmap(-1,count) as buf:
                if os.preadv(fd,[buf],offset)!=count:raise ValueError('short direct read')
                b = buf[:]
        else:
            b = os.pread(fd,count,offset)
            if len(b)!=count:raise ValueError('short buffered read')
        reads.append((offset,count))
        if phase is not None:phase['metadata' if offset==0 else 'bodies']+=perf_counter_ns()-tick
        return b
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size != START+cols//64*size:
            raise ValueError('invalid band file')
        meta = read(0,START)
        head, cat = meta[:HEADER],meta[HEADER:]
        if (sha256(head).hexdigest()!=header_pin or head!=(ident+sha256(cat).digest()).ljust(HEADER,b'\0')
                or any(cat[cols//64*CAT.size:])):
            raise ValueError('wrong band identity, directory or ancestry')
        spans = []
        j = 0
        while j<len(ids):
            end = j+1
            while end<len(ids) and ids[end]==ids[end-1]+1:end+=1
            spans.append((j,end,START+ids[j]*size,(end-j)*size))
            j = end
        if read_many is not None:
            ranges=[(off,n) for _,_,off,n in spans]
            if phase is not None:tick=perf_counter_ns()
            packed=read_many(fd,ranges)
            if phase is not None:phase['bodies']+=perf_counter_ns()-tick
            if not isinstance(packed,bytes) or len(packed)!=len(ids)*size:
                raise ValueError('incomplete selected-range payload')
            reads.extend(ranges)
        result = {}
        for j,end,offset,count in spans:
            data=read(offset,count) if read_many is None else memoryview(packed)[j*size:end*size]
            if phase is not None:tick=perf_counter_ns()
            for off,k in enumerate(ids[j:end]):
                part = bytes(data[off*size:(off+1)*size])
                if CAT.unpack_from(cat,k*CAT.size)!=(sha256(part).digest(),checksum(part)):
                    raise ValueError('incorrect selected band bytes')
                result[k] = part
            if phase is not None:phase['verify']+=perf_counter_ns()-tick
        return result,reads
    finally:
        os.close(fd)
