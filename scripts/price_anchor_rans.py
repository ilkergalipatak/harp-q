"""Independent-child price and cold endpoint: build real frames, reopen, restore every weight."""
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import numpy as np
from anchor_codec.packet_anchor import HEADER,SOURCE,gpu_blocks
from anchor_codec.q4_endpoint_split import paid_values

CAT='266d0afa425c59debc01dd3840ea3927b0cf64c217383b9909aafb0fb739da79'
FP='60d2ba4b398688ac70a78f9cb15279b12e6a09abfc0b10682a991713e646dfc1'
CAP=30<<20


def digest(raw):return sha256(raw).hexdigest()
def aligned(n):return (n+4095)//4096*4096


def frame(f,entry):
    off,n,h=entry;assert off%4096==n%4096==0 and 0<n<=512<<10
    f.seek(off);buf=f.read(n);assert len(buf)==n and digest(buf)==h
    return buf


def digits(blocks):
    b=blocks[:,16:].reshape(-1)
    a=np.empty(2*len(b),'u1');a[::2]=b&15;a[1::2]=b>>4
    return a


def run(mode):
    root=Path(os.environ['ANCHOR'])/'anchor'
    original=(root/'catalog.json').read_bytes();assert digest(original)==CAT
    rows=json.loads(original)['rows'];assert len(rows)==64
    lib=C.CDLL(str(Path('rans.so').resolve()))
    lib.hq_anchor_enc.argtypes=[C.c_char_p,C.c_size_t,C.c_void_p,C.c_size_t]
    lib.hq_anchor_dec.argtypes=[C.c_char_p,C.c_size_t,C.c_char_p,C.c_size_t,C.c_void_p]
    if mode=='build':
        entries=[];old_body=0;old_header=0;old_pad=0;new_body=0
        with (root/'base.pack').open('rb') as base,(root/'low.pack').open('rb') as low,Path('rans-low.pack').open('xb') as dst:
            for k,(a,b) in enumerate(rows):
                parent,child=frame(base,a),frame(low,b)
                for payload in (parent,child):
                    length=HEADER.unpack_from(payload)[4]
                    old_body+=length;old_header+=HEADER.size;old_pad+=len(payload)-length-HEADER.size
                blocks=gpu_blocks(parent,child,k);q=digits(blocks)
                out=C.create_string_buffer(2*len(q)+64)
                n=lib.hq_anchor_enc(q.tobytes(),len(q),out,len(out));assert 36<=n<=len(out)
                body=out.raw[:n];new_body+=n
                hdr=HEADER.pack(b'HQARNS01',k,1,len(blocks),n,bytes.fromhex(SOURCE),sha256(parent).digest(),sha256(body).digest())
                payload=hdr+body+bytes(aligned(len(hdr)+n)-len(hdr)-n)
                entries.append([a,[dst.tell(),len(payload),digest(payload)]])
                dst.write(payload)
        catalog=json.dumps(dict(format='harpq-private-conditional-low-1',source=SOURCE,rows=entries),
                           separators=(',',':'),sort_keys=True).encode()
        with open('rans-catalog.json','xb') as f:f.write(catalog)
        return dict(catalog=digest(catalog),old_body=old_body,old_header=old_header,old_padding=old_pad,
                    old_index_aligned=aligned(len(original)),child_body=new_body)
    assert mode=='verify'
    data=Path('rans-catalog.json').read_bytes();assert digest(data)==os.environ['RANS_PIN']
    cat=json.loads(data);assert cat['format']=='harpq-private-conditional-low-1' and cat['source']==SOURCE and len(cat['rows'])==64
    total=[0,0];raw_hash=sha256();weight_hash=sha256()
    with (root/'base.pack').open('rb') as base,Path('rans-low.pack').open('rb') as low:
        for i in range(32):
            strip=[];weights=[]
            for k in (2*i,2*i+1):
                a,b=cat['rows'][k];assert a==rows[k][0] and [a[0],b[0]]==total
                parent,child=frame(base,a),frame(low,b)
                total[0]+=len(parent);total[1]+=len(child)
                magic,idx,s,blocks,n,source,prior,check=HEADER.unpack_from(child)
                assert (magic,idx,s,source,prior)==(b'HQARNS01',k,1,bytes.fromhex(SOURCE),sha256(parent).digest())
                assert blocks==(3328 if k%2 else 3840) and aligned(HEADER.size+n)==len(child)
                body=child[HEADER.size:HEADER.size+n];assert sha256(body).digest()==check and not any(child[HEADER.size+n:])
                raw=gpu_blocks(parent,None,k)
                q=digits(raw)>>2;out=C.create_string_buffer(len(q))
                assert lib.hq_anchor_dec(q.tobytes(),len(q),body,n,out)==0
                full=np.frombuffer(out.raw,'u1')
                raw[:,16:]=(full[::2]|(full[1::2]<<4)).reshape(blocks,128)
                strip.append(raw.reshape(128,-1,144));weights.append(paid_values(raw).reshape(128,-1))
            raw_hash.update(np.concatenate(strip,axis=1).tobytes());weight_hash.update(np.concatenate(weights,axis=1).tobytes())
        assert not base.read(1) and not low.read(1)
    assert raw_hash.hexdigest()==SOURCE and weight_hash.hexdigest()==FP
    cold=sum(total)+aligned(len(data))
    return dict(catalog=digest(data),parent=total[0],child=total[1],catalog_bytes=len(data),
                cold=cold,cap=CAP,gap=cold-CAP,admitted=cold<=CAP,raw=SOURCE,fp32=FP)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(run(sys.argv[1]),sort_keys=True))
