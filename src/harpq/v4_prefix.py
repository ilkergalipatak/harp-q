"""HQV40001: independent 2-bit vector stages sharing an authenticated synthetic table."""
from hashlib import sha256
from struct import Struct
import numpy as np
from .integrity import crc32c
from .channel_bands import LEAF

HEAD=Struct('<8sIII32s32s32s32sI')
TABLE=Struct('<8s32sI')
BOOK='4af0b9a2be7b33fe32fdda84e2df0d3a9f4f7053ff237337f8a9ae22e7ced584'


def gaussian_table():
    rng=np.random.default_rng(620512);x=rng.standard_normal((32768,4)).astype('f8')
    c=x[:128].copy()
    for _ in range(16):
        cb=np.concatenate((c,-c));norm=(cb*cb).sum(1)
        total=np.zeros_like(c);n=np.zeros(128)
        for part in np.array_split(x,16):
            j=(2*part@cb.T-norm).argmax(1);k=j%128;sg=np.where(j<128,1,-1)
            n+=np.bincount(k,minlength=128)
            for col in range(4):total[:,col]+=np.bincount(k,part[:,col]*sg,minlength=128)
        c=np.divide(total,n[:,None],out=c,where=n[:,None]>0)
    return np.concatenate((c,-c)).astype('<f2')


def table_frame(table):
    v=np.asarray(table)
    if v.shape!=(256,4) or v.dtype!=np.dtype('<f2') or not np.isfinite(v).all():raise ValueError('invalid V4 table')
    b=v.tobytes();raw=TABLE.pack(b'HQV4CB01',sha256(b).digest(),crc32c(b))+b
    return raw+bytes(4096-len(raw))


def open_table(raw):
    if len(raw)!=4096:raise ValueError('bad V4 table size')
    v=np.frombuffer(raw,'<f2',count=1024,offset=TABLE.size).reshape(256,4)
    if table_frame(v)!=raw:raise ValueError('bad V4 table or padding')
    return v.copy()


def frame(name,row,band,stage,book,parent,body,crc=crc32c):
    if (not name or row<0 or band<0 or stage not in range(4) or len(book)!=32 or len(parent)!=32 or
            (stage==0 and parent!=book) or not body):raise ValueError('invalid V4 ancestry or coordinates')
    h=HEAD.pack(b'HQV40001',row,band,stage,sha256(name.encode()).digest(),book,parent,sha256(body).digest(),crc(body))
    raw=h+body;return raw+bytes(-len(raw)%4096)


def open_frame(raw,name,row,band,stage,book,parent,size,crc=crc32c):
    body=raw[HEAD.size:HEAD.size+size]
    if len(body)!=size or raw!=frame(name,row,band,stage,book,parent,body,crc):raise ValueError('V4 prefix verification')
    return body


def tile_coords(layer,n,m):
    if layer not in range(32) or min(n,m)<8:raise ValueError('invalid V4 sample geometry')
    return [((layer*7+i*(n//8))%n,(layer*11+i*(m//8)+3*i)%m) for i in range(8)]


def encode_tile(x,table,stage):
    x=np.asarray(x,'f4');cb=np.asarray(table,'f4');g=64 if stage==0 else 128
    if (stage not in range(4) or x.ndim!=2 or not x.size or x.shape[1]%128 or cb.shape!=(256,4)
            or not np.isfinite(x).all() or not np.isfinite(cb).all()):raise ValueError('invalid V4 tile')
    v=x.reshape(-1,g//4,4);p=v.reshape(-1,4);dots=(2*p@cb.T).reshape(len(v),g//4,256)
    norm=(cb*cb).sum(1);s=np.sqrt(np.mean(v*v,axis=(1,2)))
    for it in range(3):
        s=s.clip(0,65504).astype('<f2').astype('f4');idx=(dots-s[:,None,None]*norm).argmax(2)
        if it!=2:
            q=cb[idx];s=(v*q).sum((1,2))/np.maximum((q*q).sum((1,2)),1e-30)
    return s.astype('<f2').tobytes()+idx.astype('u1').tobytes()


def decode_body(body,rows,cols,table,stage):
    g=64 if stage==0 else 128;cb=np.asarray(table,'f4')
    if (stage not in range(4) or rows<=0 or cols<128 or cols%128 or cb.shape!=(256,4)
            or not np.isfinite(cb).all()):raise ValueError('invalid V4 geometry')
    groups=rows*cols//g
    if len(body)!=2*groups+rows*cols//4:raise ValueError('bad V4 body size')
    s=np.frombuffer(body,'<f2',count=groups).astype('f4')
    if not np.isfinite(s).all() or (s<0).any():raise ValueError('bad V4 scale')
    idx=np.frombuffer(body,'u1',offset=2*groups)
    return (cb[idx].reshape(groups,g)*s[:,None]).reshape(rows,cols)


def column_body(body,rows,cols,k,stage):
    g=64 if stage==0 else 128
    if (stage not in range(4) or rows<1 or cols<128 or cols%128 or not 0<=k<cols//128 or
            len(body)!=rows*cols*(8+g)//(4*g)):raise ValueError('invalid V4 column')
    bands=cols//128;at=2*rows*cols//g
    return (np.frombuffer(body,'u1',count=at).reshape(rows,bands,-1)[:,k].tobytes()+
            np.frombuffer(body,'u1',offset=at).reshape(rows,bands,32)[:,k].tobytes())


def purchased(blob,pins,up,down,k,h,book,up_parent,down_parent,crc=crc32c):
    """Return bodies only after all purchased leaves and both parent chains pass."""
    if h not in (3,4) or type(k)!=int or not 0<=k<112:raise ValueError('invalid V4 purchase')
    if len(blob)!=h*LEAF or pins[0]!=down_parent.hex():return None
    fs=[blob[j*LEAF:(j+1)*LEAF] for j in range(h)]
    if [sha256(f).hexdigest() for f in fs]!=pins[2:2+h]:return None
    try:
        bodies=[open_frame(fs[0],up,128*k,0,1,book,up_parent,34*4096,crc)]
        root=down_parent
        for j in range(1,h):
            bodies.append(open_frame(fs[j],down,0,k,j,book,root,34*4096,crc));root=bytes.fromhex(pins[2+j])
    except ValueError:return None
    return bodies


def reprice(rank,calls,status):
    if (len(rank)!=30 or len(set(rank))!=30 or any(type(k)!=int or not 0<=k<112 for k in rank)
            or status not in ('ok','missing','invalid')):raise ValueError('bad selected V4 groups')
    expected=sorted([k,4 if j<2 else 3,0 if status=='missing' else (4 if j<2 else 3)*LEAF,status]
                    for j,k in enumerate(rank))
    if calls!=expected:raise ValueError('read outside purchased prefix or invalid fallback')
    return sum(v[2] for v in calls)
