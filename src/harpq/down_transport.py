"""CPU feasibility screen. These records are not a serving ABI or a speed benchmark."""
from hashlib import sha256
from struct import Struct
import zlib

BLOCK=1<<16
HEADER=Struct('<I')
RAW=1<<31


def encode_record(chunk):
    encoded=zlib.compress(chunk,1)
    raw=len(encoded)>=len(chunk)
    payload=chunk if raw else encoded
    return HEADER.pack(len(payload)|(RAW if raw else 0))+bytes(payload)


def stage_upload(body):
    data=memoryview(body).cast('B')
    if not 0<len(data)<=32<<20:raise ValueError('expected one compact base')
    blob=bytearray();offsets=[0]
    for i in range(0,len(data),BLOCK):
        blob.extend(encode_record(data[i:i+BLOCK]));offsets.append(len(blob))
    return blob,offsets


def measure_stage(body):
    data=memoryview(body).cast('B')
    if not data:raise ValueError('missing stage')
    wire=blocks=raw_blocks=0
    for i in range(0,len(data),BLOCK):
        chunk=data[i:i+BLOCK]
        record=encode_record(chunk)
        word,=HEADER.unpack_from(record)
        out=record[HEADER.size:]
        if (word & ~RAW)!=len(out):raise ValueError('wrong encoded length')
        if not word & RAW:out=zlib.decompress(out)
        if out!=chunk:raise ValueError('lossless wire failed')
        wire+=len(record);blocks+=1;raw_blocks+=int(bool(word & RAW))
    return dict(plain=len(data),wire=wire,blocks=blocks,raw_blocks=raw_blocks,sha=sha256(data).hexdigest())


def counterfactual(rows,gpu,actual):
    sent=[s for name,stages in rows.items() if name not in gpu for s in stages]
    plain=sum(s['plain'] for s in sent);wire=sum(s['wire'] for s in sent)
    if not 0<=plain<=actual or actual<=0:raise ValueError('inconsistent warm payload')
    saved=plain-wire
    return dict(sent_matrices=sum(n not in gpu for n in rows),down_plain=plain,down_wire=wire,
                actual=actual,modeled=actual-saved,saved=saved,advance=20*saved>=actual)


def base_bill(stages,gpu,actual):
    """Replace only the nonresident stage-zero bytes, leaving the full warm bill in the denominator."""
    if not stages or not gpu<=stages.keys() or type(actual)!=int or actual<=0:
        raise ValueError('invalid observed bill or slot mapping')
    families={}
    for n,v in stages.items():
        if any(type(v[k])!=int or v[k]<=0 for k in ('plain','wire')):
            raise ValueError('invalid stage size')
        f=families.setdefault(n.rsplit('.',1)[-1],dict(sent=0,plain=0,wire=0))
        if n not in gpu:
            f['sent']+=1;f['plain']+=v['plain'];f['wire']+=v['wire']
    plain=sum(f['plain'] for f in families.values());wire=sum(f['wire'] for f in families.values())
    if plain>actual:raise ValueError('base bytes exceed observed warm bill')
    return dict(families=families,plain=plain,wire=wire,unchanged=actual-plain,actual=actual,
                modeled=actual-plain+wire,saved=plain-wire,advance=20*(plain-wire)>=actual)


def measure_bases(root,index,mc1,checksum,*,direct=True):
    import numpy as np
    from .anchor_native import CompactReader
    from .anchor_residency import sizes
    from .mistral_cell_reader import CellReader
    reader=(CellReader if mc1 else CompactReader)(root,index,direct=direct,checksum=checksum)
    rows={}
    try:
        buf=np.empty(max(sizes(m,1)[1] for m in index.values()),'u1')
        for n,m in sorted(index.items()):
            used,file_bytes,size=reader.load(n,1,buf)
            if used!=1 or (file_bytes,size)!=sizes(m,1):raise ValueError('unexpected stage-zero read')
            rows[n]=measure_stage(buf[:size])
    finally:reader.close()
    return rows


def clock_order(cap,i):
    if cap not in (2,4) or i not in range(4):raise ValueError('unregistered clock cell')
    return ['raw','wire'] if ((i in (0,3))==(cap==2)) else ['wire','raw']


def project_rounds(trials,expected,cap):
    """Reconstruct matched clocks only if the actual H2D bill and output were witnessed."""
    if len(trials)!=4:raise ValueError('incomplete paired rounds')
    rows=[]
    for i,pair in enumerate(trials):
        if [v[0] for v in pair]!=clock_order(cap,i):raise ValueError('unregistered order')
        row={}
        for arm,bill,digest,copy,total in pair:
            if (type(bill)!=int or bill!=expected[arm]+expected['pages'] or digest!=expected['digest']
                    or type(copy)!=int or type(total)!=int or not 0<copy<total):
                raise ValueError('bad transfer, output digest, or projection clock')
            row[arm]=[copy,total]
        rows.append(row)
    return rows


def paired_sums(rows,cap):
    # Order matters: JSON sort_keys would discard execution order if not stored separately.
    if len(rows)!=7 or any(len(v)!=4 for v in rows.values()):raise ValueError('incomplete clock')
    sums=[]
    for i in range(4):
        s={arm:[0,0] for arm in ('raw','wire')}
        for v in rows.values():
            if list(v[i])!=clock_order(cap,i):raise ValueError('wrong arm order')
            for arm,(copy,total) in v[i].items():
                if type(copy)!=int or type(total)!=int or not 0<copy<=total:raise ValueError('invalid CUDA events')
                s[arm][0]+=copy;s[arm][1]+=total
        sums.append(s)
    return dict(paired_ns=sums,advance=all(s['wire'][1]<s['raw'][1] for s in sums))
