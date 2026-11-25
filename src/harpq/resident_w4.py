"""One deterministic integer GEMV exactly representable by HARP prefix 2, Q4_0 and Q4_1."""
import argparse
import json
from pathlib import Path
import numpy as np
from .integrity import sha256_file
from .quantization import pack_2bit

SHAPES=((4096,4096),(14336,4096),(4096,14336))
_PAIRS=np.array([(-2,1),(-1,-1),(-1,0),(-1,1),(0,-2),(0,-1),(0,0),(0,1),
                 (1,-2),(1,-1),(1,0),(1,1),(-1,0),(0,1),(1,-1),(0,-2)],dtype=np.int8)


def fixture(rows,cols):
    if (min(rows,cols)<=0 or max(rows,cols)>14336 or rows*cols>14336*4096 or rows%128 or cols%128):
        raise ValueError('expected bounded complete 128x128 tiles')
    rng=np.random.Generator(np.random.PCG64(613721))
    pairs=rng.integers(-63,64,(cols//32,16),dtype=np.int16);pairs[:,0]=127
    x=np.stack((pairs,-pairs),axis=-1).reshape(-1,32);x[:,-1]+=1;x=x.ravel()
    f=dict(x=(x/128).astype('<f4'),y=np.empty(rows,'<f4'))
    for i in (0,1):
        f[f'c{i}']=np.empty((rows,cols//4),'u1')
        f[f's{i}']=np.empty((rows//128,cols//128,128),'<f2')
    for row in range(0,rows,128):
        shape=(128,cols//16,1)
        odd=2*rng.integers(0,8,shape,dtype='u1')+1;shift=rng.integers(0,16,shape,dtype='u1')
        a,b=np.moveaxis(_PAIRS[((np.arange(16,dtype='u1')*odd+shift)%16).reshape(128,cols)],-1,0)
        # Units of 1/64: a positive exact power of two for each tile row/group.
        scale=1<<rng.integers(0,3,(128,cols//128),dtype='i2')
        for i,codes,factor in ((0,a,5),(1,b,2)):
            f[f'c{i}'][row:row+128]=pack_2bit(codes).reshape(128,-1)
            f[f's{i}'][row//128]=scale.T*factor/64
        wi=(5*a+2*b)*scale.repeat(128,axis=1)
        f['y'][row:row+128]=(wi.astype('i4')@x.astype('i4'))/8192
    return f


def write(out,rows,cols):
    if (rows,cols) not in SHAPES:raise ValueError('unexpected evidence shape')
    out.mkdir(mode=0o700)
    files={}
    for name,v in fixture(rows,cols).items():
        p=out/name
        with p.open('xb') as stream:v.tofile(stream)
        files[name]=sha256_file(p)
    with (out/'receipt.json').open('x') as stream:json.dump(dict(shape=[rows,cols],files=files),stream,sort_keys=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    p.add_argument('rows',type=int);p.add_argument('cols',type=int)
    a=p.parse_args();write(a.out,a.rows,a.cols)
