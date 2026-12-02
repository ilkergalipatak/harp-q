"""Experimental column slices of authenticated B1 stripes; no re-quantization."""
from hashlib import sha256
import numpy as np
from .anchor_packets import HDR
from .integrity import crc32c
from .w2_first import length

TAGS=('g0','t1','t2','t3')
ARMS=('base','fixed8','bands8','bands28','bands56','scalar1024','all','dense')
LEAF=143360
BANDS='7909a8d0dd6f38e9aa46e98344660ad3837dc313a3bb8a0b312ac376614ac488'
SCORE='b142a82f1710276e55d24c47e23d7a6e93c021f0b0a7caeb64c448171c74ab31'
JOINT='d00d50a67110c4554c0564e8863d8d3b01fc9c3fb2f0d4f260e305b5dc87df84'


def index_requests(requests):
    unique={};plans=[]
    for req in requests:
        if not req or len(req)!=len(set(req)):raise ValueError('empty or duplicate token extent')
        plans.append([unique.setdefault(x,len(unique)) for x in req])
    return list(unique),plans


def split_bundle(blob,pins):
    parts=[blob[i*LEAF:(i+1)*LEAF] for i in range(4)]
    if len(blob)!=4*LEAF or [sha256(p).hexdigest() for p in parts]!=list(pins):
        raise ValueError('bundle digest, size or order mismatch')
    return parts


def band_part(blob,tag,cols,band):
    if tag not in TAGS or len(blob)!=length(cols,tag) or type(band)!=int or not 0<=band<cols//128:
        raise ValueError('invalid source stripe or column')
    groups=cols//128
    def take(offset,item):
        return np.frombuffer(blob,'u1',count=128*groups*item,offset=offset).reshape(128,groups,item)[:,band].tobytes()
    head=32 if tag=='t1' else 0
    return (blob[:head]+take(head,2)+(take(2*cols,2) if tag=='g0' else b'')+
            take(head+(4 if tag=='g0' else 2)*cols,32))


def band_frame(name,band,stage,parent,body,crc=crc32c):
    if not 0<=band<112 or stage not in (1,2,3) or len(parent)!=32 or not body:
        raise ValueError('invalid refinement')
    h=HDR.pack(b'HQCB0001',band,128,stage,sha256(name.encode()).digest(),parent,sha256(body).digest(),crc(body))
    data=h+body
    return data+bytes(-len(data)%4096)


def open_band(frame,name,band,stage,parent,nbytes,crc=crc32c):
    body=frame[HDR.size:HDR.size+nbytes]
    if len(body)!=nbytes or band_frame(name,band,stage,parent,body,crc)!=frame:raise ValueError('wrong column chain')
    return body


def pick(x,k):
    x=np.asarray(x)
    if x.ndim!=1 or x.size%128 or type(k)!=int or not 0<k<=x.size//128 or not np.isfinite(x).all():
        raise ValueError('invalid channel selector input')
    score=(x.reshape(-1,128).astype('f8')**2).sum(1)
    return np.sort(np.argsort(-score,kind='stable')[:k])
