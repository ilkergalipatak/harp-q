"""HQGT0001 research overlays; ordinary HQRA W2/W4 remain unmodified."""
from hashlib import sha256
from struct import Struct
import numpy as np
from .anchor_packets import frame,unframe
from .integrity import crc32c

TABLE='c01bc74420206c79a95eb545160feb67e7df4c5e66e48b7da5d2965862e5538c'
_HEADER=Struct('<8sII32s')


def sidecar(raw):
    if len(raw)!=320:raise ValueError('need 160 little-endian FP16 values')
    v=np.frombuffer(raw,'<f2')
    if not np.isfinite(v).all() or np.any(v<0):raise ValueError('invalid tail magnitude')
    h=_HEADER.pack(b'HQGTBL01',len(raw),crc32c(raw),sha256(raw).digest())
    return h+raw+bytes(4096-len(h)-len(raw))


def open_sidecar(page,pin):
    if len(page)!=4096:raise ValueError('table is not one page')
    raw=page[_HEADER.size:_HEADER.size+320]
    if sha256(raw).hexdigest()!=pin or page!=sidecar(raw):raise ValueError('table integrity')
    return np.frombuffer(raw,'<f2').reshape(8,20)


def _identity(name,stage,pin):
    if stage not in (2,3) or len(pin)!=64 or any(c not in '0123456789abcdef' for c in pin):
        raise ValueError('expected a table-bound optional stage')
    return 'HQGT0001:'+pin+':'+name


def make_tail(name,row,cols,stage,parent,body,pin,crc):
    return frame(_identity(name,stage,pin),row,cols,stage,parent,body,crc)


def open_tail(blob,name,row,cols,stage,parent,pin,crc):
    return unframe(blob,_identity(name,stage,pin),row,cols,stage,parent,crc)


def audit_pairs(data):
    """Independent little-endian decoder for wire qualification (not the serving path)."""
    bits=np.unpackbits(np.frombuffer(data,'u1'),bitorder='little').reshape(-1,2)
    return bits[:,0]+2*bits[:,1]
