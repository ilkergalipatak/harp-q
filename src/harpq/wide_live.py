"""Rank-ordered W6/30 host/device layout. Each slot is an atomic purchased prefix."""
from hashlib import sha256
import numpy as np
from .anchor_packets import HDR
from .channel_bands import LEAF, open_band
from .w2_first import length, unwrap

SHORT = length(4096,'t1') + 32*(length(128,'t1')+length(128,'t2'))
TAIL = 32*length(128,'t3')
CAPACITY = 30*SHORT+2*TAIL


def layout(slot):
    if type(slot) is not int or not 0 <= slot < 30:
        raise ValueError('invalid W6/30 slot')
    deep = slot < 2
    return slot*SHORT+min(slot,2)*TAIL, SHORT+deep*TAIL, 3+deep


def transfers(rank, admitted):
    if (len(rank)!=30 or len(set(rank))!=30 or any(type(k) is not int or not 0<=k<112 for k in rank)
            or len(set(admitted))!=len(admitted) or not set(admitted).issubset(rank)):
        raise ValueError('invalid selected or admitted W6/30 bands')
    slots=np.full(112,-1,'<i2');spans=[]
    for s,k in enumerate(rank):
        if k not in admitted:continue
        slots[k]=s;off,z,_=layout(s)
        if spans and sum(spans[-1])==off:spans[-1]=(spans[-1][0],spans[-1][1]+z)
        else:spans.append((off,z))
    return slots,spans


def _fresh_frames(raw,pins,h):
    if h not in (3,4):raise ValueError('unsupported W6/30 depth')
    if len(raw)!=h*LEAF:return None
    frames=[raw[t*LEAF:(t+1)*LEAF] for t in range(h)]
    if [sha256(f).hexdigest() for f in frames]!=pins[2:2+h]:return None
    return frames


def _validate(frames,pins,up,down,k,parent,crc):
    try:
        bodies=[unwrap(frames[0],up,128*k,4096,'t1',parent,crc)]
        root=bytes.fromhex(pins[0])
        for j in range(1,len(frames)):
            bodies.append(open_band(frames[j],down,k,j,root,32*length(128,f't{j}'),crc))
            root=bytes.fromhex(pins[2+j])
    except ValueError:
        return None
    return b''.join(bodies)


def unpack_prefix(raw,pins,h,up,down,k,parent,crc):
    fs=_fresh_frames(raw,pins,h)
    return None if fs is None else _validate(fs,pins,up,down,k,parent,crc)


class PrefixProof:
    """One record per coordinate, no tensor or previous file contents retained."""
    def __init__(self):self.seen={}

    def open(self,raw,pins,h,up,down,k,parent,crc):
        frames=_fresh_frames(raw,pins,h)
        if frames is None:return None,False
        key=up,down,k;identity=(parent,tuple(pins));entry=self.seen.get(key)
        if entry is not None and entry[0]==identity and entry[1]>=h:
            ns=(length(4096,'t1'),32*length(128,'t1'),TAIL,TAIL)
            return b''.join(f[HDR.size:HDR.size+n] for f,n in zip(frames,ns)),True
        body=_validate(frames,pins,up,down,k,parent,crc)
        if body is not None:self.seen[key]=(identity,h)
        return body,False
