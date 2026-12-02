"""Physical parents and demand-filled verified V4 frames; the model never sees a future route."""
from hashlib import sha256
import numpy as np
from harpq.anchor_native import CompactReader
from harpq.b1_reader import Reader
from harpq.v4_prefix import BOOK,HEAD,column_body,open_frame
from replay_channel_bands import direct

BOOK_BYTES=bytes.fromhex(BOOK)


class Parents:
    def __init__(self,a,ix,gates,cat,crc):
        self.att=CompactReader(a.attention,{n:m for n,m in ix.items() if '.self_attn.' in n},checksum=crc)
        self.gate=Reader(a.gates,gates,'t',crc);self.ix=ix;self.cat=cat;self.bank=a.bank
        self.max_payload=max(self.att.max_payload,self.gate.max_payload,112*36*4096)
        self.roots={};self.crc=crc

    def close(self):
        self.att.close();self.gate.close()

    def load(self,n,d,out,*,before_write=None):
        if '.self_attn.' in n:return self.att.load(n,d,out,before_write=before_write)
        if n.endswith('gate_proj'):return self.gate.load(n,d,out,before_write=before_write)
        i=int(n.split('.')[2]);role=n.split('.')[-1].split('_')[0];cm=self.cat[str(i)]
        if d!=1 or role not in ('up','down'):raise ValueError('wrong V4 parent')
        r,c=self.ix[n]['shape'];body=36*c;frame=(HEAD.size+body+4095)//4096*4096
        total=cm[role+'_bytes'];raw,charged=direct(self.bank/(n+'.g0'),0,total,total)
        if len(raw)!=r//128*frame or sha256(raw).hexdigest()!=cm[role]:raise ValueError('parent digest')
        if n not in self.roots:
            hashes=[];columns=[sha256() for _ in range(112)] if role=='down' else []
            for j in range(r//128):
                f=raw[j*frame:(j+1)*frame];b=open_frame(f,n,j*128,0,0,BOOK_BYTES,BOOK_BYTES,body,self.crc)
                if role=='up':hashes.append(sha256(f).digest())
                else:
                    for k,h in enumerate(columns):h.update(column_body(b,128,c,k,0))
            if columns:
                hashes=[h.digest() for h in columns]
                if any(h.hex()!=page[0] for h,page in zip(hashes,cm['pages'],strict=True)):
                    raise ValueError('down column ancestry')
            self.roots[n]=hashes
        if before_write:before_write()
        size=r//128*body
        out[:size].reshape(-1,body)[:]=np.ndarray((r//128,body),'u1',buffer=raw,offset=HEAD.size,strides=(frame,1))
        return 1,charged,size
