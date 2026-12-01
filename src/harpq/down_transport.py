"""CPU feasibility screen. These records are not a serving ABI or a speed benchmark."""
from hashlib import sha256
from struct import Struct
import zlib

BLOCK=1<<16
HEADER=Struct('<I')
RAW=1<<31


def measure_stage(body):
    data=memoryview(body).cast('B')
    if not data:raise ValueError('missing stage')
    wire=blocks=raw_blocks=0
    for i in range(0,len(data),BLOCK):
        chunk=data[i:i+BLOCK]
        encoded=zlib.compress(chunk,1)
        raw=len(encoded)>=len(chunk)
        payload=chunk if raw else encoded
        record=HEADER.pack(len(payload)|(RAW if raw else 0))+bytes(payload)
        word,=HEADER.unpack_from(record)
        out=record[HEADER.size:]
        if (word & ~RAW)!=len(out):raise ValueError('wrong encoded length')
        if not word & RAW:out=zlib.decompress(out)
        if out!=chunk:raise ValueError('lossless wire failed')
        wire+=len(record);blocks+=1;raw_blocks+=int(raw)
    return dict(plain=len(data),wire=wire,blocks=blocks,raw_blocks=raw_blocks,sha=sha256(data).hexdigest())


def counterfactual(rows,gpu,actual):
    sent=[s for name,stages in rows.items() if name not in gpu for s in stages]
    plain=sum(s['plain'] for s in sent);wire=sum(s['wire'] for s in sent)
    if not 0<=plain<=actual or actual<=0:raise ValueError('inconsistent warm payload')
    saved=plain-wire
    return dict(sent_matrices=sum(n not in gpu for n in rows),down_plain=plain,down_wire=wire,
                actual=actual,modeled=actual-saved,saved=saved,advance=20*saved>=actual)
