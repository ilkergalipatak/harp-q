"""Weight-only exceptions for a diagnostic overlay; never an HQBF stage."""
from hashlib import sha256
import struct
import mmap
import os
import stat
import numpy as np
from .integrity import crc32c

HEAD=struct.Struct('<8s32s32sII')

def largest(words,offset,k,pos=None,mag=None):
    """Exact top-k BF16 magnitudes, ties by smaller global index, bounded merge."""
    u=np.asarray(words)
    if u.dtype!='<u2' or not u.size or k<1 or offset<0 or offset+u.size>2**32:
        raise ValueError('bad BF16 stripe')
    v=u.reshape(-1)&32767
    if v.max()>=0x7f80:raise ValueError('nonfinite checkpoint')
    keep=min(k,len(v));t=np.partition(v,len(v)-keep)[-keep]
    above=np.flatnonzero(v>t);tie=np.flatnonzero(v==t)[:keep-len(above)]
    j=np.concatenate((above,tie));p=(j+offset).astype('<u4');m=v[j]
    if pos is not None:p=np.concatenate((pos,p));m=np.concatenate((mag,m))
    order=np.lexsort((p,-m.astype('i4')))[:k]
    return p[order],m[order]

def page(name,bank,numel,lane,indices,words):
    i=np.asarray(indices);v=np.asarray(words)
    if (lane not in ('top','random') or len(bytes.fromhex(bank))!=32 or not 256<=numel<2**32 or
            i.dtype!='<u4' or v.dtype!='<u2' or i.shape!=(256,) or v.shape!=i.shape or
            i[-1]>=numel or np.any(i[1:]<=i[:-1]) or np.any((v&32767)>=0x7f80)):raise ValueError('bad sparse overlay')
    body=i.tobytes()+v.tobytes()
    h=HEAD.pack(b'HQSX0001',sha256((name+':'+lane).encode()).digest(),bytes.fromhex(bank),numel,crc32c(body))
    return h+body+bytes(4096-len(h)-len(body))

def unpage(f,name,bank,numel,lane):
    if len(f)!=4096:raise ValueError('short overlay')
    i=np.frombuffer(f,'<u4',count=256,offset=HEAD.size);v=np.frombuffer(f,'<u2',count=256,offset=HEAD.size+1024)
    if f!=page(name,bank,numel,lane,i,v):raise ValueError('overlay identity, CRC or padding')
    return i,v

def load_page(path,name,bank,numel,digest,*,direct=True):
    if direct and not hasattr(os,'O_DIRECT'):raise RuntimeError('O_DIRECT unavailable')
    try:fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|(os.O_DIRECT if direct else 0))
    except FileNotFoundError:return None
    with os.fdopen(fd,'rb',buffering=0) as f,mmap.mmap(-1,4096) as buf:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size!=4096 or f.readinto(buf)!=4096 or sha256(buf).hexdigest()!=digest:
            raise ValueError('wrong sparse page file')
        i,v=unpage(buf[:],name,bank,numel,'top')
        return i.tobytes()+v.tobytes()
