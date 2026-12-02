"""HQVS3201: smaller purchases of unchanged V4 refinements. Not a HARP v2 reader."""
from hashlib import sha256
import numpy as np
from .conditional_up import VBANK
from .integrity import crc32c
from .v4_prefix import BOOK,HEAD

QUOTAS=dict(down=(84,176,48,0),shallow=(161,161,0,0),up=(205,96,29,0),balanced=(106,102,98,6))
ARMS={'sub-'+k+'-'+mode:(v,mode=='twopass') for k,v in QUOTAS.items() for mode in ('energy','twopass')}
UP=9*4096;DN=11*4096;BUNDLE=UP+3*DN
INPUT_D='4ae83dabe2094a89478f7dc593e64cda6f86890bf2df68ee03149b85bc11c2c5'
SEAL_D='7ad119a89ae97eaa11dd140b1de5adde1c6c0137068fbaf7b3a527162b7cc089'


def sub_bill(q):
    if len(q)!=4 or any(type(n)!=int or not 0<=n<=448 for n in q) or not q[1]>=q[2]>=q[3]:raise ValueError('invalid prefix')
    return 32*(q[0]*UP+sum(q[1:])*DN)


def cut_up(body,j):
    if len(body)!=34*4096 or j not in range(4):raise ValueError('wrong up leaf')
    return body[j*2048:(j+1)*2048]+body[8192+j*32768:8192+(j+1)*32768]


def cut_down(body,j):
    if len(body)!=34*4096 or j not in range(4):raise ValueError('wrong down leaf')
    a=np.frombuffer(body,'u1').reshape(32,-1)
    return a[:,:256].tobytes()+a[:,256:].reshape(4096,32)[:,8*j:8*(j+1)].tobytes()


def join(parts,role):
    if role not in ('up','down') or len(parts)!=4 or any(len(p)!=(34816 if role=='up' else 40960) for p in parts):
        raise ValueError('incomplete quarters')
    if role=='up':return b''.join(p[:2048] for p in parts)+b''.join(p[2048:] for p in parts)
    scales=parts[0][:8192]
    if any(p[:8192]!=scales for p in parts[1:]):raise ValueError('disagreeing repeated scales')
    codes=np.concatenate([np.frombuffer(p,'u1',offset=8192).reshape(4096,8) for p in parts],axis=1)
    return np.concatenate([np.frombuffer(scales,'u1').reshape(32,256),codes.reshape(32,4096)],axis=1).tobytes()


def decode(body,role,table):
    r,c,g=(32,4096,128) if role=='up' else (4096,32,32)
    if role not in ('up','down') or len(body)!=r*c//4+2*r*c//g:raise ValueError('wrong small body')
    n=r*c//g;sc=np.frombuffer(body,'<f2',count=n).astype('f4');idx=np.frombuffer(body,'u1',offset=2*n)
    if not np.isfinite(sc).all() or (sc<0).any():raise ValueError('bad small scale')
    return (table[idx].astype('f4').reshape(n,g)*sc[:,None]).reshape(r,c)


def subframe(name,k,j,parent,body,crc=crc32c):
    role=name.rsplit('.',1)[-1].removesuffix('_proj')
    if (role not in ('up','down') or not 0<=k<448 or j not in ((1,) if role=='up' else (1,2,3))
        or len(parent)!=32 or len(body)!=(34816 if role=='up' else 40960)):raise ValueError('wrong small frame')
    tag=sha256(bytes.fromhex(VBANK)+name.encode()).digest()
    raw=HEAD.pack(b'HQVS3201',k,32,j,tag,bytes.fromhex(BOOK),parent,sha256(body).digest(),crc(body))+body
    return raw+bytes(-len(raw)%4096)


def open_subframe(raw,name,k,j,parent,crc=crc32c):
    role=name.rsplit('.',1)[-1].removesuffix('_proj');n=34816 if role=='up' else 40960
    body=raw[HEAD.size:HEAD.size+n]
    if subframe(name,k,j,parent,body,crc)!=raw:raise ValueError('invalid small frame')
    return body


def small_span(k,role,h):
    if type(k)!=int or not 0<=k<448 or role not in ('up','down') or type(h)!=int or (
            h!=1 if role=='up' else not 1<=h<=3):raise ValueError('bad fine span')
    return k*BUNDLE+(0 if role=='up' else UP),UP if role=='up' else h*DN,448*BUNDLE


def verified(raw,pins,name,k,role,h,root,crc=crc32c):
    _,length,_=small_span(k,role,h)
    if len(raw)!=length or len(pins)!=128:return None
    sz=UP if role=='up' else DN;parts=[]
    for j in range(h):
        frame=raw[j*sz:(j+1)*sz];digest=sha256(frame).digest();at=32*(j+int(role=='down'))
        if pins[at:at+32]!=digest:return None
        try:parts.append(open_subframe(frame,name,k,j+1,root,crc))
        except ValueError:return None
        root=digest
    return parts
