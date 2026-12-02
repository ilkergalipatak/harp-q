"""Development-only channel order; original B1 frame semantics are unchanged."""
from hashlib import sha256
import struct
import numpy as np
from .integrity import crc32c
from .w2_first import length

HEAD=struct.Struct('<8sII32sI')
WIDTH=14336
SEED=831207
MAPS='dd067612d51edda4a0d90b8d7c5a67db77fb5d325e1a9c9186f8a9f05cdfcc38'
PACKED='1268efdbd7498c5549372d3c35455d9a621fc6e5b5d90e91deacc23d33859a5e'
DEVICE_MAP_BYTES=2*32*WIDTH*8
HOST_MAP_BYTES=DEVICE_MAP_BYTES+(1<<20)+(2<<20)
GATE_INPUT='6b9fbfed5abe3c884d12bd31cdc77659c7e7b42ca86de18ef4294ca08a0ca960'
QUALITY='f86939adb06a43afcd828ce1f41e3136860fef472de9b002b1e6397ae4c74ddb'


def orders(counts,sketch,*,width=128,pool=1024):
    n=len(counts);idx=np.arange(n)
    if (counts.shape!=(n,) or counts.dtype.kind not in 'iu' or np.min(counts)<0 or sketch.ndim!=2 or
        sketch.shape[0]!=n or sketch.dtype.kind!='i' or n>65535 or width<1 or pool%width or n%pool):raise ValueError('wrong fit geometry')
    freq=np.lexsort((idx,-counts.astype('i8')));out=[]
    for start in range(0,n,pool):
        rem=freq[start:start+pool];v=sketch[rem].astype('f8')
        v/=np.maximum(1,np.linalg.norm(v,axis=1))[:,None]
        live=np.arange(len(rem))
        while len(live):
            seed=live[0];others=live[1:]
            # Remaining order is descending frequency then ID; keep that order on ties.
            take=others[np.argsort(-(v[others]@v[seed]),kind='stable')[:width-1]]
            chosen=np.r_[seed,take];out.extend(rem[chosen])
            live=live[~np.isin(live,chosen)]
    return freq.astype('<u2'),np.asarray(out,'<u2')


def encode_map(order,layer):
    o=np.asarray(order)
    if o.shape!=(WIDTH,) or o.dtype.kind not in 'ui' or not np.array_equal(np.sort(o),np.arange(WIDTH)) or not 0<=layer<32:
        raise ValueError('invalid channel permutation')
    body=o.astype('<u2').tobytes()
    z=HEAD.pack(b'HQPM0001',layer,WIDTH,sha256(body).digest(),crc32c(body))+body
    return z+bytes(-len(z)%4096)


def verify_order(counts,sketch,freq,coact,*,width=128,pool=1024):
    """Check a *sealed* fit, without assuming that two BLASes break cosine ties alike."""
    n=len(counts);ids=np.arange(n);freq=np.asarray(freq);coact=np.asarray(coact)
    if (not n or width<1 or pool<width or pool%width or n%pool or counts.shape!=(n,) or
            sketch.ndim!=2 or sketch.shape[0]!=n or sketch.dtype.kind!='i' or sketch.dtype.itemsize>2 or
            not 1<=sketch.shape[1]<=64 or not np.array_equal(freq,np.lexsort((ids,-counts.astype('i8')))) or
            coact.dtype.kind not in 'iu' or not np.array_equal(np.sort(coact),ids)):raise ValueError('bad fitted map')
    sk=sketch.astype('i8');norm=np.maximum(1,np.sqrt(np.einsum('ij,ij->i',sk,sk).astype('f8')))
    tol=32*np.finfo('f8').eps
    for start in range(0,n,pool):
        live=freq[start:start+pool]
        for j in range(start,start+pool,width):
            chosen=coact[j:j+width];seed=chosen[0]
            if seed!=live[0] or not np.isin(chosen,live).all():raise ValueError('invalid pool or seed')
            rest=live[~np.isin(live,chosen)]
            def cosine(q):return (sk[q]@sk[seed])/(norm[q]*norm[seed])
            if width>1:
                scores=cosine(chosen[1:])
                if np.any(np.diff(scores)>tol) or (rest.size and cosine(rest).max()>scores.min()+tol):
                    raise ValueError('not a top cosine group')
            live=rest


def decode_map(blob,layer):
    if len(blob)!=32768:raise ValueError('wrong map size')
    o=np.frombuffer(blob,'<u2',count=WIDTH,offset=HEAD.size)
    if encode_map(o,layer)!=blob:raise ValueError('map identity or padding')
    return o.copy()


def shuffle_up(parts,tag,cols,order):
    """Gather complete output rows, preserving scales, codewords and matrix dictionary."""
    n=len(parts)*128
    if (tag not in ('g0','t1') or np.shape(order)!=(n,) or not np.array_equal(np.sort(order),np.arange(n))
            or any(len(p)!=length(cols,tag) for p in parts)):raise ValueError('wrong up stripes or permutation')
    header=parts[0][:32] if tag=='t1' else b''
    if any(not p.startswith(header) for p in parts):raise ValueError('up stripes have different dictionaries')
    planes=[];offset=len(header)
    for count in ([2*cols,2*cols,32*cols] if tag=='g0' else [2*cols,32*cols]):
        v=np.concatenate([np.frombuffer(p,'u1',count=count,offset=offset).reshape(128,-1) for p in parts])
        planes.append(v[order].reshape(len(parts),-1));offset+=count
    return [header+b''.join(v[j].tobytes() for v in planes) for j in range(len(parts))]
