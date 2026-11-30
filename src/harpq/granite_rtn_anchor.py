"""RTN8-g32 endpoint experiment. Raw ordered stripe bodies, NOT HQRA0001 files."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np


@dataclass(frozen=True)
class Stage:
    index:int
    parent:bytes
    body:bytes
    digest:bytes


def _digest(cols,i,parent,body):
    return sha256(b"harpq-rtn8g32-reference-v1"+cols.to_bytes(4,"little")+bytes([i])+parent+body).digest()


def _pack(d):
    v=d.reshape(-1,4)
    return (v[:,0]|(v[:,1]<<2)|(v[:,2]<<4)|(v[:,3]<<6)).tobytes()


def encode(weight):
    w=np.asarray(weight,dtype="f4")
    if w.ndim!=2 or w.shape[0]!=128 or w.shape[1]<128 or w.shape[1]%128 or not np.isfinite(w).all():
        raise ValueError("expected finite tile-aligned stripe")
    x=w.reshape(-1,32)
    s=(np.abs(x).max(1,keepdims=True)/127).astype("<f2")
    if not np.isfinite(s).all():raise ValueError("scale out of range")
    sf=s.astype("f4")
    q=np.rint(np.abs(x)/np.where(sf>0,sf,1)).clip(0,127).astype("u1")
    base=(np.signbit(x).astype("u1")<<1)|(q>>6)
    bodies=(s.tobytes()+_pack(base),*(_pack((q>>i)&3) for i in (4,2,0)))
    parent=bytes(32);stages=[]
    for i,body in enumerate(bodies):
        h=_digest(w.shape[1],i,parent,body);stages.append(Stage(i,parent,body,h));parent=h
    return tuple(stages)


def decode(stages,cols):
    n=128*cols
    if cols<128 or cols%128 or not 1<=len(stages)<=4:
        raise ValueError("expected contiguous prefix stripe bodies")
    parent=bytes(32);ordered_bodies=[]
    for i,p in enumerate(stages):
        if (not isinstance(p,Stage) or p.index!=i or p.parent!=parent or len(p.body)!=n//4+(n//16 if i==0 else 0)
                or _digest(cols,i,parent,p.body)!=p.digest):
            raise ValueError("invalid progressive dependency, shape or digest")
        ordered_bodies.append(p.body);parent=p.digest
    scales=np.frombuffer(ordered_bodies[0],"<f2",count=n//32).astype("f4").reshape(-1,1)
    if not np.isfinite(scales).all() or np.any(scales<0):raise ValueError("invalid scales")
    def unpack(body):
        return ((np.frombuffer(body,"u1")[:,None]>>np.array([0,2,4,6],"u1"))&3).reshape(-1,32)
    hi=unpack(ordered_bodies[0][n//16:])
    mag=hi&1
    for p in ordered_bodies[1:]:mag=(mag<<2)|unpack(p)
    width=1<<(8-2*len(ordered_bodies))
    level=mag.astype("f4")*width+(width-1)*.5
    return (np.where(hi>=2,-scales,scales)*level).reshape(128,cols)
