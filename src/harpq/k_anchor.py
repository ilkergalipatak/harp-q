"""Experimental lossless K-anchor prefixes. Not HQRA and not an independent quantizer."""
from hashlib import sha256
from struct import Struct
import re
import numpy as np
from .integrity import crc32c

WIDTH={'Q4_K':(80,64),'Q6_K':(82,64,64)}  # bytes per 256 weights at each stage
HDR=Struct('<8s4sIIII32s32s32sI')


def split(kind, blocks):
    widths=WIDTH[kind]
    x=np.asarray(blocks)
    if x.dtype!=np.uint8 or x.ndim!=2 or not len(x) or x.shape[1]!=sum(widths):
        raise ValueError('invalid GGML block geometry')
    q=x[:,16:] if kind=='Q4_K' else x[:,:128]
    def plane(shift):
        a=(q>>shift)&0x33
        return a[:,::2] | (a[:,1::2]<<2)
    hi,lo=plane(2),plane(0)
    if kind=='Q4_K':pieces=(np.concatenate((x[:,:16],hi),1),lo)
    else:pieces=(x[:,128:],hi,lo)  # qh, signed scales, fp16 d
    return [p.tobytes() for p in pieces]


def join(kind, parts):
    widths=WIDTH[kind]
    if not 1<=len(parts)<=len(widths) or not len(parts[0]) or len(parts[0])%widths[0]:
        raise ValueError('invalid prefix')
    n=len(parts[0])//widths[0]
    if any(len(p)!=w*n for p,w in zip(parts,widths)):raise ValueError('invalid plane size')
    x=[np.frombuffer(p,'u1').reshape(n,-1) for p in parts]
    def expand(p):
        a=np.empty((n,128),'u1');a[:,::2]=p&0x33;a[:,1::2]=(p>>2)&0x33
        return a
    i=0 if kind=='Q4_K' else 1
    if len(parts)<=i:q=np.full((n,128),0x88,'u1')
    else:
        hi=x[i][:,-64:]
        q=(expand(hi)<<2) | (expand(x[i+1]) if len(x)>i+1 else 0x22)
    return np.concatenate((x[0][:,:16],q) if i==0 else (q,x[0]),1)


def layout(name,kind,rows,cols,i):
    if (not re.fullmatch(r'[a-zA-Z0-9_.]+',name) or name in ('.','..') or
        type(rows)!=int or type(cols)!=int or min(rows,cols)<=0 or rows%128 or cols%256 or
        not 0<=i<len(WIDTH[kind])):raise ValueError('invalid matrix/stage')
    size=rows*(cols//256)*WIDTH[kind][i]
    return size,4096+((size+4095)//4096)*4096


def header(name,kind,rows,cols,i,body,parent,checksum):
    return header_digests(name,kind,rows,cols,i,len(body),parent,sha256(body).digest(),checksum(body))


def header_digests(name,kind,rows,cols,i,size,parent,body_sha,crc):
    return HDR.pack(b'HQKA0001',kind.encode(),rows,cols,i,size,sha256(name.encode()).digest(),parent,body_sha,crc)


def put(root,name,kind,rows,cols,parts,checksum=crc32c):
    if len(parts)!=len(WIDTH[kind]):raise ValueError('incomplete packaging')
    meta=dict(kind=kind,shape=[rows,cols],sha=[],size=[])
    parent=bytes(32)
    for i,body in enumerate(parts):
        size,total=layout(name,kind,rows,cols,i)
        if len(body)!=size:raise ValueError('wrong stage payload')
        h=header(name,kind,rows,cols,i,body,parent,checksum)
        digest=sha256()
        with (root/f'{name}.{i}').open('xb') as f:
            for chunk in (h,bytes(4096-len(h)),body,bytes(total-4096-size)):
                f.write(chunk);digest.update(chunk)
        parent=digest.digest();meta['sha'].append(digest.hexdigest());meta['size'].append(total)
    return meta


def get(root,name,meta,depth,checksum=crc32c):
    kind=meta['kind'];r,c=meta['shape'];parent=bytes(32);parts=[];bill=0
    if type(depth)!=int or not 1<=depth<=len(WIDTH[kind]):raise ValueError('unsupported prefix')
    for i in range(depth):
        size,total=layout(name,kind,r,c,i)
        if meta['size'][i]!=total:raise ValueError('wrong sealed geometry')
        try:f=(root/f'{name}.{i}').open('rb')
        except FileNotFoundError:
            if not i:raise
            break
        with f:
            page=f.read(4096);body=f.read(size);pad=f.read(total-4096-size)
            if len(body)!=size or len(pad)!=total-4096-size or any(pad) or f.read(1):
                raise ValueError('bad file size or padding')
        h=header(name,kind,r,c,i,body,parent,checksum)
        digest=sha256(page);digest.update(body);digest.update(pad)
        if page!=h+bytes(4096-len(h)) or digest.hexdigest()!=meta['sha'][i]:
            raise ValueError('stage identity, checksum or ancestry')
        parts.append(body);parent=digest.digest();bill+=total
    return parts,bill
