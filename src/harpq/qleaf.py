"""HQLF0001 optional stage-2 page catalog for an authenticated HQRA W4 up matrix."""
from hashlib import sha256
import os
from struct import Struct
import numpy as np
from .integrity import crc32c

HEAD=Struct("<8sIII32s32s")
REC=Struct("<32sI")
BLOCK=4096
SEAL="0e8517ba1e055bf8d7c4817ad7004767bf9afa1ca4bb68bfa5d53a04b01a58b5"
PINS=dict(fit="ecfd0bd514679797fa962a609bce5a8f0471caa54c418d73f7dae3a77d47ac7d",
          wiki="a14684a3d439bc3cf4bdcab39b986bdf8ec4d4ebcc215e85f1242f33536b32b5",
          play="fcdc78641e8362628f806e6ff6ff39c1a056442ac00119eda141f7907d6c2745")


def costs(rows):
    if type(rows)!=int or rows<=0 or rows%128:raise ValueError("invalid matrix shape")
    size=HEAD.size+rows//128*32+rows//4*REC.size
    return size,924-(size+4095)//4096,924


def grade(rows):
    if set(rows)!={"warm","cold","inline","static","oracle"}:raise ValueError("missing arm")
    hidden={};down={};denoms=np.asarray(rows["warm"])[:,[0,2]]
    for k,v in rows.items():
        raw=np.asarray(v)
        if (raw.shape!=(64,4) or not np.isfinite(raw).all() or raw.min()<0 or
                not np.array_equal(raw[:,[0,2]],denoms) or min(raw.sum(0)[[0,2]])<=0
                or (raw[:,1]>raw[:,0]*(1+1e-12)).any()):
            raise ValueError("not a matched panel")
        den,got,post,rem=raw.sum(0);hidden[k]=float(got/den);down[k]=float(1-rem/post)
    if max(hidden[k] for k in ("warm","cold","static"))>hidden["oracle"]+1e-12:
        raise ValueError("oracle violated")
    def passed(k):
        return (hidden[k]>=.5 and hidden[k]-hidden["static"]>=.10 and hidden[k]>hidden["inline"]
                and down[k]>=.3 and down[k]>down["static"])
    return dict(hidden=hidden,down=down,passed=passed("warm"),cold_passed=passed("cold"))


def header(name,layout,rows):
    return HEAD.pack(b"HQLF0001",rows,4096,2,bytes.fromhex(layout),sha256(name.encode()).digest())


def build_table(name,layout,parents,bodies,checksum=crc32c):
    if (not parents or len(bodies)!=len(parents)*32 or
            any(len(p)!=32 or p==bytes(32) for p in parents) or any(len(b)!=BLOCK for b in bodies)):
        raise ValueError("incomplete W4 ancestry or page file")
    return (header(name,layout,len(parents)*128)+b"".join(parents)+
            b"".join(REC.pack(sha256(b).digest(),checksum(b)) for b in bodies))


class LeafIndex:
    def __init__(self,data,pin,name,layout,rows):
        if (len(data)!=costs(rows)[0] or sha256(data).hexdigest()!=pin or
                not data.startswith(header(name,layout,rows))):
            raise ValueError("wrong catalog identity")
        self.data=data;self.count=rows//4;self.start=HEAD.size+rows//128*32

    def verify(self,i,parent,body,checksum=crc32c):
        if not 0<=i<self.count:raise ValueError("page out of bounds")
        off=HEAD.size+(i//32)*32
        if len(body)!=4096 or parent!=self.data[off:off+32] or parent==bytes(32):
            raise ValueError("page requires its authenticated W4 stripe")
        h,crc=REC.unpack_from(self.data,self.start+i*REC.size)
        if sha256(body).digest()!=h or checksum(body)!=crc:raise ValueError("bad page checksum")
        return body


def optional_catalog(path,pin,name,layout,rows):
    try:
        with path.open("rb") as f:data=f.read(costs(rows)[0]+1)
    except FileNotFoundError:return None
    return LeafIndex(data,pin,name,layout,rows)


def open_pages(path,count,*,direct=True):
    flags=os.O_RDONLY | (os.O_DIRECT if direct else 0)
    try:fd=os.open(path,flags)
    except FileNotFoundError:return None
    if os.fstat(fd).st_size!=count*4096:
        os.close(fd);raise ValueError("truncated or foreign residual file")
    return fd


def read_selected(fd,buf,ids,index,parents,checksum=crc32c):
    """Read sorted, unique pages only. No H2D is permitted before return."""
    if (not len(ids) or len(buf)!=len(ids)*4096 or len(parents)!=index.count//32 or
            ids[0]<0 or ids[-1]>=index.count or any(b<=a for a,b in zip(ids,ids[1:]))):
        raise ValueError("invalid sorted page request")
    calls=0;start=0
    for end in range(1,len(ids)+1):
        if end!=len(ids) and ids[end]==ids[end-1]+1:continue
        seg=buf[4096*start:4096*end];off=4096*int(ids[start])
        if hasattr(os,"preadv"):n=os.preadv(fd,[seg],off)
        else:  # Buffered CPU fixture on hosts without preadv; GPU evidence requires preadv.
            data=os.pread(fd,len(seg),off);n=len(data);seg[:n]=data
        if n!=len(seg):raise OSError("short page extent")
        calls+=1;start=end
    for j,i in enumerate(ids):
        index.verify(int(i),parents[int(i)//32],bytes(buf[4096*j:4096*(j+1)]),checksum)
    return calls
