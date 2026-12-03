"""Write real aligned two-plane frames once; replay them without the original weight pack."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
try:
    from harpq.packet_anchor import SOURCE,decode,encode
except ModuleNotFoundError as exc:
    if exc.name!='harpq.packet_anchor':raise
    from anchor_local.packet_anchor import SOURCE,decode,encode


INDEX='f2928a17220bdb9fc3cce30a9f23cc9374872c270e48ff60cbde043390d9e303'
OUT='60d2ba4b398688ac70a78f9cb15279b12e6a09abfc0b10682a991713e646dfc1'


def build(root):
    twin=Path(os.environ['TWIN']);index=(twin/'common.json').read_bytes()
    assert sha256(index).hexdigest()==INDEX
    meta=json.loads(index);offset,_,shape,kind,dims=meta['rows']['blk.16.ffn_down.weight']
    assert [offset,shape,kind,dims]==[699392000,[4096,8064],'Q4_K',[4096,14336]]
    pack=twin/'common.pack';assert pack.stat().st_size==meta['size']==2253774848
    with pack.open('rb') as f:
        f.seek(offset);raw=f.read(33030144)
    assert sha256(raw).hexdigest()==SOURCE
    w=np.frombuffer(raw,'u1').reshape(4096,56,144)
    root.mkdir(mode=0o700)
    with (root/'base.pack').open('xb') as a,(root/'low.pack').open('xb') as b:
        rows=[]
        for j in range(64):
            i,side=divmod(j,2)
            x=w[i*128:(i+1)*128,30 if side else 0:56 if side else 30].reshape(-1,144)
            p,c=encode(x,j);pair=[]
            for f,buf in ((a,p),(b,c)):
                pair.append([f.tell(),len(buf),sha256(buf).hexdigest()]);f.write(buf)
            rows.append(pair)
    with (root/'catalog.json').open('x') as f:
        json.dump(dict(format='harpq-private-anchor-1',source=SOURCE,rows=rows),f,separators=(',',':'),sort_keys=True)


def verify(root,pin,full):
    catalog=(root/'catalog.json').read_bytes();assert sha256(catalog).hexdigest()==pin
    m=json.loads(catalog);assert m['source']==SOURCE and len(m['rows'])==64
    hashes=[sha256(),sha256()];totals=[0,0];counts=[0,0]
    with ExitStack() as st:
        streams=[st.enter_context((root/'base.pack').open('rb'))]
        if full:streams.append(st.enter_context((root/'low.pack').open('rb')))
        for i in range(32):
            row=[];w=[]
            for k in (2*i,2*i+1):
                chunks=[]
                for s,f in enumerate(streams):
                    offset,size,h=m['rows'][k][s]
                    assert offset==f.tell()==totals[s] and 0<size<=512<<10 and size%4096==0
                    buf=f.read(size);assert len(buf)==size and sha256(buf).hexdigest()==h
                    totals[s]+=size;counts[s]+=1;chunks.append(buf)
                p=chunks[0];c=chunks[1] if full else None
                if full:row.append(decode(p,c,k,raw=True).reshape(128,-1,144))
                weight=decode(p,c,k).reshape(128,-1)
                assert weight.shape==(128,6656 if k%2 else 7680) and np.isfinite(weight).all()
                w.append(weight)
            if full:hashes[0].update(np.concatenate(row,axis=1).tobytes())
            hashes[1].update(np.concatenate(w,axis=1).tobytes())
        assert all(f.read(1)==b'' for f in streams)
    sig=[h.hexdigest() for h in hashes]
    if full:assert sig==[SOURCE,OUT]
    return dict(packets=counts,bytes=totals,aligned=sum(totals),catalog_bytes=len(catalog),
                billed_with_catalog=sum(totals)+((len(catalog)+4095)//4096)*4096,
                catalog=pin,raw=sig[0] if full else None,fp32=sig[1])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    root=Path('anchor')
    if sys.argv[1]=='build':
        build(root);print(sha256((root/'catalog.json').read_bytes()).hexdigest())
    elif sys.argv[1] in ('coarse','paid'):
        print(json.dumps(verify(root,sys.argv[2],sys.argv[1]=='paid'),sort_keys=True))
    else:raise ValueError('unknown operation')
