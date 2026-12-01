"""Experimental HQRA0001 packets. Deliberately incompatible with HARP v2."""
from hashlib import sha256
from struct import Struct
from contextlib import ExitStack
from os import fstat

import numpy as np
from .integrity import crc32c

HDR = Struct('<8sIII32s32s32sI')
MAGIC = b'HQRA0001'


def length(cols, stage):
    if type(cols) is not int or cols <= 0 or cols % 128 or stage not in range(4):
        raise ValueError('expected tile-aligned group128 and stage 0..3')
    return cols * (34 if stage == 0 else 32)


def frame_size(cols, stage):
    return (HDR.size + length(cols,stage) + 4095) // 4096 * 4096


def header(name, row, cols, stage, parent, digest, crc):
    if (not name or row < 0 or row % 128 or len(parent)!=32 or
            (stage==0) != (parent==bytes(32))):
        raise ValueError('invalid packet identity or parent')
    return HDR.pack(MAGIC,row,cols,stage,sha256(name.encode()).digest(),parent,digest,crc)


def frame(name, row, cols, stage, parent, body, checksum=crc32c):
    if len(body)!=length(cols,stage): raise ValueError('bad payload size')
    h=header(name,row,cols,stage,parent,sha256(body).digest(),checksum(body))
    return h+body+bytes(frame_size(cols,stage)-len(h)-len(body))


def unframe(blob, name, row, cols, stage, parent, checksum=crc32c):
    if len(blob)!=frame_size(cols,stage): raise ValueError('bad aligned frame size')
    end=HDR.size+length(cols,stage)
    body=blob[HDR.size:end]
    if (any(blob[end:]) or blob[:HDR.size]!=header(name,row,cols,stage,parent,
            sha256(body).digest(),checksum(body))):
        raise ValueError('bad identity, ancestry, digest, CRC32C or padding')
    return body


def _pack(digits):
    v=(digits.astype('u1') & 3).reshape(-1,4)
    return (v[:,0] | (v[:,1]<<2) | (v[:,2]<<4) | (v[:,3]<<6)).tobytes()


def _groups(weight):
    w=np.asarray(weight,dtype='f4')
    if w.ndim!=2 or w.shape[0]!=128 or not np.isfinite(w).all():
        raise ValueError('expected a finite 128-row stripe')
    length(w.shape[1],0)
    return w.reshape(-1,128)


def encode_stripe(weight):
    g=_groups(weight)
    return _encode_groups(g,(np.abs(g).max(1)/7).astype('<f2'))


def _encode_groups(g,scale):
    if not np.isfinite(scale).all(): raise ValueError('FP16 scale overflow')
    s=scale.astype('f4')[:,None]
    magnitude=np.abs(g)/np.where(s>0,s,1)
    q=np.rint(magnitude).clip(0,7).astype('i1')
    base=(np.signbit(g).astype('u1')<<1) | (q>>2)
    bodies=[scale.tobytes()+_pack(base),_pack(q)]
    value=q.astype('f4')
    for factor in (4,16):
        delta=np.rint((magnitude-value)*factor).clip(-2,1).astype('i1')
        bodies.append(_pack(delta))
        value+=delta.astype('f4')/factor
    return tuple(bodies)


def decode_stripe(bodies, cols):
    if not 1<=len(bodies)<=4 or any(len(b)!=length(cols,i) for i,b in enumerate(bodies)):
        raise ValueError('expected complete prefix')
    s=np.frombuffer(bodies[0],'<f2',count=cols).astype('f4')[:,None]
    if not np.isfinite(s).all() or s.min()<0: raise ValueError('invalid scale')
    def digits(body,offset=0):
        v=np.frombuffer(body,'u1',offset=offset)
        return ((v[:,None]>>np.array([0,2,4,6],'u1'))&3).reshape(-1,128)
    hi=digits(bodies[0],2*cols)
    sign=np.where(hi>=2,np.float32(-1),np.float32(1))
    val=((hi&1)*4).astype('f4')
    val+=1 if len(bodies)==1 else digits(bodies[1])
    for i,body in enumerate(bodies[2:]):
        z=digits(body).astype('i1')
        val+=np.where(z>=2,z-4,z)/(4 if i==0 else 16)
    return ((sign*val)*s).reshape(128,cols)


def read_matrix(root,name,meta,depth,checksum=crc32c):
    """Yield only the available contiguous prefix, one verified stripe at a time."""
    rows,cols=meta['shape']
    if (depth not in (1,2,3,4) or rows<=0 or rows%128 or '/' in name or not name
            or len(meta['size'])!=4 or len(meta['sha'])!=4):
        raise ValueError('invalid matrix request')
    with ExitStack() as stack:
        files=[]
        for i in range(depth):
            try: f=stack.enter_context((root/f'{name}.{i}').open('rb'))
            except FileNotFoundError:
                if i==0: raise
                break
            if fstat(f.fileno()).st_size!=meta['size'][i] or meta['size'][i]!=rows//128*frame_size(cols,i):
                raise ValueError('invalid file length')
            files.append(f)
        hashes=[sha256() for f in files]
        for row in range(0,rows,128):
            bodies=[]; parent=bytes(32); total=0
            for i,f in enumerate(files):
                blob=f.read(frame_size(cols,i))
                bodies.append(unframe(blob,name,row,cols,i,parent,checksum))
                hashes[i].update(blob);parent=sha256(blob).digest();total+=len(blob)
            yield row,tuple(bodies),total
        if [h.hexdigest() for h in hashes]!=meta['sha'][:len(files)]:
            raise ValueError('stage file differs from sealed manifest')


def paired_gate(windows,reference):
    x,y=(np.asarray(v,dtype='f8') for v in (windows,reference))
    if x.shape!=(64,) or y.shape!=x.shape or not np.isfinite([x,y]).all():
        raise ValueError('expected two matching 64-window loss panels')
    delta=(x-y).reshape(32,2).mean(1)
    draws=np.random.default_rng(620300).integers(0,32,size=(10000,32))
    upper=float(np.quantile(delta[draws].mean(1),.95))
    return dict(delta_nll=float(delta.mean()),upper95=upper,within_one_percent=upper<=np.log(1.01).item())
