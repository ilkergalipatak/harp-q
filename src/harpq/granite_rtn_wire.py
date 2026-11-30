"""HQRG3201: authenticated group32 RTN-aligned prefix frames, distinct from HQRA0001."""
from hashlib import sha256
from .anchor_packets import HDR
from .anchor_native import CompactReader
from .granite_rtn_anchor import encode
from .integrity import crc32c

MAGIC=b"HQRG3201"


def length(cols,stage):
    if type(cols)!=int or cols<=0 or cols%128 or stage not in range(4):raise ValueError("bad stripe")
    return cols*(40 if stage==0 else 32)


def frame_size(cols,stage):
    return (HDR.size+length(cols,stage)+4095)//4096*4096


def projection_bill(part,depth):
    """Full Granite expert is 1024 rows in eight stripes, not one tile."""
    if part not in ("input","output") or depth not in range(1,5):raise ValueError("bad projection/prefix")
    cols=1024 if part=="input" else 512
    return tuple(8*sum(f(cols,s) for s in range(depth)) for f in (frame_size,length))


def bodies(w):
    return tuple(s.body for s in encode(w))


def frame(name,row,cols,stage,parent,body,checksum=crc32c):
    if (row<0 or row%128 or not name or not name.isascii() or len(parent)!=32 or
            (not any(parent))!=(stage==0) or len(body)!=length(cols,stage)):
        raise ValueError("invalid packet identity, dependency or length")
    h=HDR.pack(MAGIC,row,cols,stage,sha256(name.encode()).digest(),parent,sha256(body).digest(),checksum(body))
    return h+body+bytes(frame_size(cols,stage)-len(h)-len(body))


def unframe(blob,name,row,cols,stage,parent,checksum=crc32c):
    if len(blob)!=frame_size(cols,stage):raise ValueError("bad frame length")
    body=blob[HDR.size:HDR.size+length(cols,stage)]
    if blob!=frame(name,row,cols,stage,parent,body,checksum):
        raise ValueError("bad RTN frame version, identity, padding, parent, CRC or SHA")
    return body


class Reader(CompactReader):
    frame_size=staticmethod(frame_size)
    length=staticmethod(length)
    unframe=staticmethod(unframe)
