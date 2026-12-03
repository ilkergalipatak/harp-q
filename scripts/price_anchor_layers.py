"""Layer-stratified, content-blind selection. Never read native weights during reopen."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import price_anchor_parent as fmt
from anchor_layer_price import select_layers
from anchor_codec.anchor_parent import pack_parent
from anchor_codec.q4_endpoint_split import paid_values

INDEX='f2928a17220bdb9fc3cce30a9f23cc9374872c270e48ff60cbde043390d9e303'
PACK='74dbf289b8484306a875a3892c0697854ea29ecd5f189b61e0963397d23855ad'


def layer(root,layer,native,codec):
    d=root/f'layer.{layer}';d.mkdir(mode=0o700)
    src=fmt.h(native);w=np.frombuffer(native,'u1').reshape(4096,56,144)
    fp=hashlib.sha256();coarse=hashlib.sha256();rows=[]
    with (d/'base.pack').open('xb') as pb,(d/'low.pack').open('xb') as cb:
        for i in range(32):
            strip=w[128*i:128*(i+1)]
            fp.update(paid_values(strip.reshape(-1,144)).tobytes())
            top=strip.copy();top[:,:,16:] &= 0xcc;coarse.update(top.tobytes())
            for side,sl in enumerate((slice(0,30),slice(30,56))):
                k=2*i+side;raw=strip[:,sl].reshape(-1,144);n=len(raw)
                b=raw[:,16:].ravel()
                q=np.empty(2*b.size,'u1');q[::2]=b&15;q[1::2]=b>>4
                p=fmt.envelope(fmt.PM,k,n,pack_parent(raw,codec.encode),fmt.ZERO,src)
                c=fmt.envelope(fmt.CM,k,n,codec.encode(q&3,q>>2),hashlib.sha256(p).digest(),src)
                rows.append([[pb.tell(),len(p),fmt.h(p)],[cb.tell(),len(c),fmt.h(c)]])
                pb.write(p);cb.write(c)
    cat=fmt.pad(json.dumps(dict(format='harpq-parent-conditional-1',source=src,rows=rows),
                           sort_keys=True,separators=(',',':')).encode())
    with (d/'catalog.4k').open('xb') as f:f.write(cat)
    return dict(layer=layer,raw=src,fp32=fp.hexdigest(),coarse=coarse.hexdigest(),index=fmt.h(cat))


def main(mode):
    root=Path.cwd();codec=fmt.Rans(root/'rans.so')
    if mode=='build':
        twin=Path(os.environ['TWIN']);s=(twin/'common.json').read_bytes();assert fmt.h(s)==INDEX
        ix=json.loads(s);chosen,kinds=select_layers(ix['rows']);out=[]
        with (twin/'common.pack').open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==PACK and os.fstat(f.fileno()).st_size==ix['size']
            for i in chosen:
                off,_,_,_,_=ix['rows'][f'blk.{i}.ffn_down.weight'];f.seek(off)
                buf=f.read(33030144);assert len(buf)==33030144
                out.append(layer(root,i,buf,codec))
        return dict(chosen=chosen,kinds=kinds,pack=PACK,index=INDEX,records=out)
    assert mode in ('coarse','full')
    pin=(root/'build.json').read_bytes();assert fmt.h(pin)==os.environ['BUILD_PIN']
    spec=json.loads(pin);data=[]
    for record in spec['records']:
        os.environ.update(PARENT_PIN=record['index'],COARSE_PIN=record['coarse'])
        os.chdir(root/f"layer.{record['layer']}")
        data.append(dict(layer=record['layer'],**fmt.verify(codec,mode=='full',record['raw'],record['fp32'])))
    return dict(records=data,admitted=sum(r['admitted'] for r in data))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(main(sys.argv[1]),sort_keys=True,allow_nan=False))
