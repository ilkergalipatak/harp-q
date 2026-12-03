"""Private authenticated transport of existing HQLANE and native twin bytes."""
from hashlib import sha256
from struct import Struct
import zlib
import numpy as np
from anchor_codec.anchor_parent import pack_parent,unpack_parent
from gate_transport import ROLE,MID,TAIL,base_blocks,base_bytes,high_digits,native_bytes,native_from,parts,records

HDR=Struct('<8sIB3xII32s32s32s');ZERO=bytes(32);MAGIC=b'HQGT001\0'
ENTRY=Struct('<IB3xQQ32s8x');INDEX=Struct('<8sQ48x')


def pad(n):return (n+4095)//4096*4096
def h(b):return sha256(b).digest()
def roles(b,n):
    if len(b)!=16*n:raise ValueError('incomplete gate/up group')
    return [b[i:i+n] for i in range(0,len(b),n)]


def frame(k,s,raw,payload,dep):
    v=HDR.pack(MAGIC,k,s,len(raw),len(payload),h(raw),dep,h(payload))+payload
    return v+bytes(pad(len(v))-len(v))


def open_frame(k,s,data,dep):
    magic,idx,stage,n,size,identity,parent,body=HDR.unpack_from(data)
    end=HDR.size+size
    if (magic,idx,stage,parent)!=(MAGIC,k,s,dep) or not 0<size or end>len(data) or len(data)!=pad(end) or any(data[end:]):
        raise ValueError('bad frame, padding or dependency')
    payload=data[HDR.size:end]
    if h(payload)!=body:raise ValueError('body checksum')
    return payload,n,identity


def checked(raw,n,pin):
    if len(raw)!=n or h(raw)!=pin:raise ValueError('wrong reconstructed source')
    return raw


def pick(options):
    return min(options,key=lambda b:(pad(HDR.size+len(b)),b[0]!=0,len(b),b[0]))


def bundle(triple,flag):
    p,m,t=triple
    if t is None:return p+m
    return b''.join(native_bytes(a,b,c,flag) for a,b,c in zip(roles(p,ROLE),roles(m,MID),roles(t,TAIL),strict=True))


def encode(k,p,m,t,static,flag,codec):
    if (t is None)!=(k//14%2==1) or static!=bundle((p,m,t),flag):raise ValueError('native twin endpoint differs')
    top=[];sign=[];native=[];bb=roles(p,ROLE);mb=roles(m,MID)
    even=t is not None
    for i,(base,middle) in enumerate(zip(bb,mb,strict=True)):
        raw=base_blocks(base);hi=high_digits(raw).ravel()
        top.append(pack_parent(raw,codec.encode))
        bit=np.unpackbits(np.frombuffer(middle[:65536],'u1'),bitorder='little')
        sign.append(middle[65536:]+codec.encode(bit,hi))
        if even:
            q=np.frombuffer(static,'u1',2048*144,i*2048*144).reshape(-1,144)[:,16:].reshape(-1,4,32)
            low=np.stack((q&3,(q>>4)&3),axis=2).ravel()
            native.extend((top[-1],codec.encode(low,hi)))
    bp=pick([b'\0'+p,b'\1'+records(top)]);bm=pick([b'\0'+m,b'\1'+records(sign)])
    fp=frame(k,0,p,bp,ZERO);fm=frame(k,1,m,bm,h(fp));ft=frame(k,2,t,b'\0'+t,h(fm)) if even else None
    opts=[b'\0'+static,b'\1'+zlib.compress(static,6),b'\2'+records([bp,bm]+([t] if even else []))]
    if even:opts.append(b'\3'+records(native))
    bs=pick(opts);fs=frame(k,3,static,bs,ZERO)
    return [fp,fm,ft,fs],bs[0]


def decode_parent(data,codec):
    if data[:1]==b'\0':return data[1:]
    if data[:1]!=b'\1':raise ValueError('invalid parent mode')
    return b''.join(base_bytes(unpack_parent(v,2048,codec.decode)) for v in parts(data[1:],16))


def decode_mid(data,p,codec):
    if data[:1]==b'\0':return data[1:]
    if data[:1]!=b'\1':raise ValueError('invalid middle mode')
    out=[]
    for role,v in zip(roles(p,ROLE),parts(data[1:],16),strict=True):
        hi=high_digits(base_blocks(role)).ravel();q=codec.decode(hi,v[4096:])
        if (q>1).any():raise ValueError('nonbinary sign stream')
        out.append(np.packbits(q,bitorder='little').tobytes()+v[:4096])
    return b''.join(out)


def decode_static(data,k,flag,codec):
    mode=data[0];data=data[1:];even=k//14%2==0
    if mode==0:return data
    if mode==1:
        n=16*(2048*144 if even else ROLE+MID)
        z=zlib.decompressobj();v=z.decompress(data,n+1)
        if len(v)!=n or not z.eof or z.unused_data or z.unconsumed_tail:raise ValueError('bad static deflate')
        return v
    if mode==2:
        a,b,*c=parts(data,3 if even else 2);p=decode_parent(a,codec)
        return bundle((p,decode_mid(b,p,codec),c[0] if c else None),flag)
    if mode!=3 or not even:raise ValueError('bad static mode')
    it=iter(parts(data,32));out=[]
    for a,b in zip(it,it,strict=True):
        raw=unpack_parent(a,2048,codec.decode);hi=high_digits(raw)
        out.append(native_from(raw,4*hi+codec.decode(hi.ravel(),b).reshape(hi.shape)))
    return b''.join(out)


def restore(k,frames,flag,codec):
    p,m,t,s=frames
    body,n,pin=open_frame(k,0,p,ZERO);bp=checked(decode_parent(body,codec),n,pin)
    body,n,pin=open_frame(k,1,m,h(p));bm=checked(decode_mid(body,bp,codec),n,pin)
    tail=None
    if t is not None:
        body,n,pin=open_frame(k,2,t,h(m))
        if body[:1]!=b'\0':raise ValueError('bad terminal mode')
        tail=checked(body[1:],n,pin)
    body,n,pin=open_frame(k,3,s,ZERO)
    static=checked(decode_static(body,k,flag,codec),n,pin)
    if static!=bundle((bp,bm,tail),flag):raise ValueError('different paid endpoints')
    return [bp,bm,tail,static]
