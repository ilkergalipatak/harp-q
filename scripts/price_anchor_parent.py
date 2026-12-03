"""Price one registered independent-parent codec; base/full verifies open no original weights."""
import ctypes as C
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import numpy as np
from anchor_codec.anchor_parent import pack_parent,unpack_parent
from anchor_codec.packet_anchor import HEADER,SOURCE,ZERO,gpu_blocks
from anchor_codec.q4_endpoint_split import paid_values

LOWCAT='3116323800a8add6e174579a479acc8e1e70357323f64a14b028009da319d46a'
FP='60d2ba4b398688ac70a78f9cb15279b12e6a09abfc0b10682a991713e646dfc1'
PM,CM=b'HQAPAR01',b'HQACLD01'


def h(raw):return sha256(raw).hexdigest()
def pad(raw):return raw+bytes(-len(raw)%4096)


class Rans:
    def __init__(self,path):
        self.lib=C.CDLL(str(path.resolve()))
        self.lib.hq_anchor_enc.argtypes=[C.c_char_p,C.c_size_t,C.c_void_p,C.c_size_t]
        self.lib.hq_anchor_dec.argtypes=[C.c_char_p,C.c_size_t,C.c_char_p,C.c_size_t,C.c_void_p]

    def encode(self,q,ctx):
        out=C.create_string_buffer(2*len(q)+64)
        n=self.lib.hq_anchor_enc(((ctx<<2)|q).tobytes(),len(q),out,len(out))
        if not 36<=n<=len(out):raise ValueError('parent rANS encode failed')
        return out.raw[:n]

    def decode(self,ctx,body):
        out=C.create_string_buffer(len(ctx))
        if self.lib.hq_anchor_dec(ctx.tobytes(),len(ctx),body,len(body),out):raise ValueError('invalid rANS child')
        return np.frombuffer(out.raw,'u1')&3


def envelope(magic,k,n,body,prior,source=SOURCE):
    return pad(HEADER.pack(magic,k,int(magic!=PM),n,len(body),bytes.fromhex(source),prior,sha256(body).digest())+body)


def payload(frame,magic,k,n,prior,source_id=SOURCE):
    m,i,s,count,length,source,parent,check=HEADER.unpack_from(frame)
    assert (m,i,s,count,source,parent)==(magic,k,int(magic!=PM),n,bytes.fromhex(source_id),prior)
    end=HEADER.size+length;assert length>0 and end<=len(frame)==(end+4095)//4096*4096 and not any(frame[end:])
    value=frame[HEADER.size:end];assert sha256(value).digest()==check
    return value


def read(f,entry):
    start,n,digest=entry
    assert start==f.tell() and start%4096==n%4096==0 and 0<n<=512<<10
    frame=f.read(n);assert len(frame)==n and h(frame)==digest
    return frame


def strip(sha,pieces):
    sha.update(np.concatenate(pieces,axis=1).tobytes())


def build(codec):
    old=Path(os.environ['ANCHOR'])/'anchor';encoded=Path(os.environ['LOW_ROOT'])
    cat=(encoded/'rans-catalog.json').read_bytes();assert h(cat)==LOWCAT
    rows=json.loads(cat)['rows'];assert len(rows)==64
    new=[];coarse=sha256()
    with (old/'base.pack').open('rb') as base,(encoded/'rans-low.pack').open('rb') as low,open('base.pack','xb') as pb,open('low.pack','xb') as cb:
        for i in range(32):
            parts=[]
            for k in (2*i,2*i+1):
                a,b=rows[k];p0=read(base,a);c0=read(low,b);raw=gpu_blocks(p0,None,k);n=len(raw)
                assert n==(3328 if k%2 else 3840)
                child=payload(c0,b'HQARNS01',k,n,sha256(p0).digest())
                p=envelope(PM,k,n,pack_parent(raw,codec.encode),ZERO)
                c=envelope(CM,k,n,child,sha256(p).digest())
                new.append([[pb.tell(),len(p),h(p)],[cb.tell(),len(c),h(c)]])
                pb.write(p);cb.write(c);parts.append(raw.reshape(128,-1,144))
            strip(coarse,parts)
        assert not base.read(1) and not low.read(1)
    cat=json.dumps(dict(format='harpq-parent-conditional-1',source=SOURCE,rows=new),separators=(',',':'),sort_keys=True).encode()
    with open('catalog.4k','xb') as f:f.write(pad(cat))
    return dict(index=h(pad(cat)),coarse=coarse.hexdigest())


def restore(codec,p,c,k,source=SOURCE):
    n=3328 if k%2 else 3840
    raw=unpack_parent(payload(p,PM,k,n,ZERO,source),n,codec.decode)
    if c is not None:
        body=payload(c,CM,k,n,sha256(p).digest(),source)
        b=raw[:,16:].ravel();ctx=np.empty(2*len(b),'u1')
        ctx[::2]=(b>>2)&3;ctx[1::2]=b>>6
        q=codec.decode(ctx,body)
        raw[:,16:]|=(q[::2]|(q[1::2]<<4)).reshape(n,128)
    return raw


def verify(codec,full,source=SOURCE,fp_expected=FP):
    data=Path('catalog.4k').read_bytes();assert h(data)==os.environ['PARENT_PIN']
    raw_cat=data.rstrip(b'\x00');assert pad(raw_cat)==data
    cat=json.loads(raw_cat);assert cat['format']=='harpq-parent-conditional-1' and cat['source']==source and len(cat['rows'])==64
    raw_hash=sha256();fp=sha256()
    with ExitStack() as st:
        base=st.enter_context(open('base.pack','rb'));low=st.enter_context(open('low.pack','rb')) if full else None
        for i in range(32):
            parts=[];ws=[]
            for k in (2*i,2*i+1):
                a,b=cat['rows'][k];out=restore(codec,read(base,a),read(low,b) if full else None,k,source)
                parts.append(out.reshape(128,-1,144))
                if full:ws.append(paid_values(out).reshape(128,-1))
            strip(raw_hash,parts)
            if full:strip(fp,ws)
        assert not base.read(1) and (not full or not low.read(1))
        parent=base.tell();child=low.tell() if full else 0
    assert raw_hash.hexdigest()==(source if full else os.environ['COARSE_PIN'])
    if full:assert fp.hexdigest()==fp_expected
    total=len(data)+parent+child
    return dict(mode='full' if full else 'coarse',raw=raw_hash.hexdigest(),fp32=fp.hexdigest() if full else None,
                parent=parent,child=child,catalog=len(data),cold=total,cap=30<<20,margin=(30<<20)-total,admitted=total<=30<<20)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    action,=sys.argv[1:];codec=Rans(Path('rans.so'))
    if action=='build':r=build(codec)
    elif action in ('full','coarse'):r=verify(codec,action=='full')
    else:raise ValueError(action)
    print(json.dumps(r,sort_keys=True,allow_nan=False))
