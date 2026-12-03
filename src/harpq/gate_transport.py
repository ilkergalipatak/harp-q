"""Two on-disk orders for the same native Q4 gate/up digits; no quantizer fitting."""
from struct import Struct
import numpy as np

ROLE=163840
MID=69632
TAIL=61440
LENGTH=Struct('<I')


def base_blocks(raw):
    if len(raw)!=ROLE:raise ValueError('wrong base role length')
    m=np.frombuffer(raw,'u1',32768).reshape(2048,16)
    packed=np.frombuffer(raw,'u1',offset=32768).reshape(2048,64)
    q=np.empty((2048,128),'u1');q[:,::2]=(packed&51)<<2;q[:,1::2]=((packed>>2)&51)<<2
    return np.column_stack((m,q))


def base_bytes(raw):
    if raw.shape!=(2048,144) or raw.dtype!=np.uint8:raise ValueError('wrong Q4 geometry')
    q=raw[:,16:]
    return raw[:,:16].tobytes()+(((q[:,::2]>>2)&51)|(q[:,1::2]&204)).tobytes()


def high_digits(b):
    q=b[:,16:].reshape(2048,4,32)
    return np.stack(((q>>2)&3,q>>6),axis=2).reshape(128,4096)


def native_bytes(base,mid,tail,flag):
    if len(mid)!=MID or len(tail)!=TAIL or flag.dtype!=np.bool_ or flag.shape!=(4096,) or flag.sum()!=256:
        raise ValueError('wrong middle, terminal or lane map')
    unpack=lambda v:np.unpackbits(np.frombuffer(v,'u1'),bitorder='little').reshape(128,-1)
    raw=base_blocks(base);q=high_digits(raw)*4+2*unpack(mid[:65536])
    q[:,flag]+=unpack(mid[65536:]);q[:,~flag]+=unpack(tail)
    return native_from(raw,q)


def native_from(blocks,q):
    v=q.reshape(2048,4,2,32);u=v[:,:,0]|(v[:,:,1]<<4)
    return np.column_stack((blocks[:,:16],u.reshape(2048,128))).tobytes()


def groups():
    count=[0,0]
    for k in range(448):
        parity=(k//14)%2;hit=count[parity]<(34,16)[parity];count[parity]+=1
        yield k,hit


def sample_cells():
    rows={}
    for k,hit in groups():rows.setdefault((k//14,hit),[]).append(k)
    return [(v[(len(v)-1)//2],len(v),hit) for (_,hit),v in rows.items()]


def charges(layer,hit,p,m,t,static):
    if not 0<=layer<32 or bool(t)!=(layer%2==0) or min(p,m,static)<=0 or any(n<0 or n%4096 for n in (p,m,t,static)):
        raise ValueError('unexpected aligned frame costs')
    return 9*(p+m)+6*t,(6 if hit else 9)*static


def records(parts):
    return b''.join(LENGTH.pack(len(p))+p for p in parts)


def parts(data,count):
    view=memoryview(data);off=0
    for _ in range(count):
        if len(view)-off<4:raise ValueError('short length')
        n=LENGTH.unpack_from(view,off)[0];off+=4
        if not 0<n<=len(view)-off:raise ValueError('invalid record')
        yield bytes(view[off:off+n]);off+=n
    if off!=len(view):raise ValueError('trailing bytes')
