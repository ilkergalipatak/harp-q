"""Physical two-layer experiment, not a new default pack or a latency clock."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from harpq.anchor_packets import read_matrix
from harpq.integrity import sha256_file
from harpq.mc1_band_file import fetch, publish
from harpq.mc1_down_bands import replacement
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cells import decode
from screen_mc1_down_bands import CAP, KEYS, PACK, captures, read, require

RAW = 'bb315df05f9adf534241c73d320664e8d9891ce6edaf5d1f8aa739d3b1c6c8e8'
REPORT = '52c9da677e07abff75845360e68684d21caa9a748ca50f6a9d24b568c86e85ad'


def probe(pack, capture, lib, prior, out):
    from marian_encoder_stage import checksum
    crc = checksum(lib)
    raw = read(prior/'raw.json',RAW)
    require(read(prior/'verified.json',REPORT)['advance'] and raw['capture']==CAP)
    mats = read(pack/'manifest.json',PACK)['matrices']
    xs = captures(capture)
    results = {}
    for i,depth in [(0,3),(1,4)]:
        n = f'model.layers.{i}.mlp.down_proj'
        meta = mats[n]
        spec = (n,*meta['shape'],depth,meta['sha'][:depth])
        rv = raw['layers'][n]
        require(rv['depth'] == depth and rv['stages'] == spec[-1])
        stripes = []
        codes = np.empty((4096,3584),'u1')
        for row,parts,_ in read_matrix(pack,wire_name(n),meta,depth,crc):
            require(row == 128*len(stripes) and len(parts)==depth)
            codes[row:row+128] = np.frombuffer(parts[-1],'u1').reshape(128,3584)
            stripes.append(parts)
        require(len(stripes)==32)
        path = out/(n+'.mbl1')
        pin = publish(path,spec,codes,crc)
        cases = []
        for j in range(24):
            for col,key in [(1,'dynamic'),(2,'fixed')]:
                mask = np.unpackbits(np.frombuffer(bytes.fromhex(rv[key][j]),'u1'),bitorder='little').astype(bool)
                ids = np.flatnonzero(mask).tolist()
                require(len(mask)==224 and len(ids)==112)
                got,reads = fetch(path,spec,pin,ids,direct=True,checksum=crc)
                expected = [(0,12288)]
                for band in ids:
                    off = 12288+65536*band
                    if len(expected)>1 and sum(expected[-1])==off:
                        a,b=expected.pop();expected.append((a,b+65536))
                    else:expected.append((off,65536))
                require(reads==expected and sum(v for _,v in reads)==replacement()[0] and list(got)==ids)
                # Independent row-major slices spanning every output, not the catalog publisher.
                for k,body in got.items():
                    b = np.frombuffer(body,'u1').reshape(4096,16)
                    require(np.array_equal(b,codes.reshape(4096,224,16)[:,k,:]))
                observed = None
                if j in (0,12):
                    x = xs[j//12][0,i].astype('f8')
                    observed = 0.
                    colmask = np.repeat(mask,64)
                    for s,p in enumerate(stripes):
                        buf = np.zeros((128,224,16),'u1')
                        for k,body in got.items():
                            buf[:,k] = np.frombuffer(body,'u1',count=2048,offset=s*2048).reshape(128,16)
                        hi,lo,partial = [decode(v,14336) for v in (p,p[:-1],(*p[:-1],buf.tobytes()))]
                        actual = np.where(colmask,partial,lo)
                        require(np.array_equal(actual,np.where(colmask,hi,lo)))
                        d = hi.astype('f8')@x-actual.astype('f8')@x
                        observed += np.square(d).sum()
                    np.testing.assert_allclose(observed,rv['errors'][j][col],rtol=1e-9,atol=1e-16)
                cases.append(dict(source=KEYS[j//12],position=j%12,policy=key,mask=rv[key][j],
                                  reads=reads,bytes=sum(v for _,v in reads),sse=observed))
        results[n] = dict(depth=depth,stages=meta['sha'][:depth],header=pin,file=sha256_file(path),
                          file_size=path.stat().st_size,cases=cases)
    return dict(screen=REPORT,raw=RAW,method='O_DIRECT/preadv',layers=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pack','capture','lib','prior','out'):p.add_argument(n,type=Path)
    print(json.dumps(probe(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
