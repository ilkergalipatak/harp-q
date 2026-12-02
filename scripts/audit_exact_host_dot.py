"""Check native host up dots on authenticated real tiles and archived real inputs (not clocks)."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_exact_host_ranges import ledger, verified
from harpq.integrity import sha256_file
from harpq.v4_prefix import BOOK, decode_body, open_frame, open_table, tile_coords


def audit(sample, reuse, library):
    pins=ledger('mistral-midpoint-v4.sha256')
    def file(n):
        return verified(sample/n,pins['mistral-v4-prefix-v1/sample/'+n])
    result=json.loads(file('result.json').read_text()); frames=file('samples.frames')
    if result['book']!=BOOK or result['samples']!=sha256_file(frames):
        raise ValueError('sample identity')
    cb=open_table(file('table.page').read_bytes()).astype('f4'); book=bytes.fromhex(BOOK)
    rp=ledger('mistral-v4-residual-cache.sha256'); panels=('reuse-screen','reuse-confirm')
    inputs={}
    for n in panels:
        p=n+'/witness.npz'
        with np.load(verified(reuse/p,rp[p]),allow_pickle=False) as f:
            inputs[n]=[f[f'L{i:02d}_x'] for i in range(32)]
        if any(v.shape!=(4096,) or v.dtype!=np.float32 or not np.isfinite(v).all() for v in inputs[n]):
            raise ValueError('invalid saved activation')
    lib=ct.CDLL(str(library.resolve())); op=lib.hq_v4_host_up
    op.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,
                 ct.c_void_p,ct.c_void_p,ct.c_int]; op.restype=ct.c_int
    ids=np.zeros(1,'u1'); worst=0.; worst_abs=0.; identical=0; cases=0; digest=sha256()
    with frames.open('rb') as f:
        for i in range(32):
            for role, nr, nc, depth in [('up',112,32,2),('down',32,112,4)]:
                name=f'model.layers.{i}.mlp.{role}_proj'
                for (row,col),entry in zip(tile_coords(i,nr,nc),result['records'][name],strict=True):
                    if entry['tile']!=[row,col] or entry['frames']!=[8192]*depth:
                        raise ValueError('unexpected tile')
                    root=book
                    for stage in range(depth):
                        raw=f.read(8192)
                        b=open_frame(raw,name,row,col,stage,book,root,(34 if stage else 36)*128)
                        root=sha256(raw).digest()
                        if stage==0 and role=='up': body=b
                    if role!='up':continue
                    compact=np.frombuffer(body,'u1'); dense=decode_body(body,128,128,cb,0).astype('f8')
                    # A real fragment at its actual column offset; not a complete model stripe.
                    full=np.zeros(36*4096,'u1')
                    full[:4*4096].reshape(128,32,4)[:,col]=compact[:512].reshape(128,4)
                    full[4*4096:].reshape(128,32,32)[:,col]=compact[512:].reshape(128,32)
                    for n in panels:
                        x=inputs[n][i]; sub=x[128*col:128*(col+1)]; ref=dense@sub.astype('f8')
                        ys=[]
                        for p,v in ((compact,sub),(full,x)):
                            y=np.empty(128,'f4')
                            if op(p.ctypes.data,len(p),1,len(v),ids.ctypes.data,1,cb.ctypes.data,
                                  v.ctypes.data,y.ctypes.data,1):
                                raise ValueError('native host dot failed')
                            diff=y-ref; err=np.linalg.norm(diff)/max(1e-20,np.linalg.norm(ref))
                            if not 0<=err<=2e-6:raise ValueError('FP64 oracle mismatch')
                            worst=max(worst,float(err));worst_abs=max(worst_abs,float(np.abs(diff).max()))
                            ys.append(y);digest.update(y.astype('<f4').tobytes())
                        identical+=int(ys[0].tobytes()==ys[1].tobytes()); cases+=1
        if f.read(1):raise ValueError('trailing frames')
    return dict(samples=sha256_file(frames),library=sha256_file(library),source=sha256_file(
        Path(__file__).resolve().parents[1]/'native/src/v4_host_up.cpp'),tiles=256,cases=cases,
        comparisons=2*cases,compact_and_embedded_equal=identical,worst_relative=worst,
        worst_absolute=worst_abs,outputs=digest.hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('sample','reuse','library','out'):p.add_argument(n,type=Path)
    a=p.parse_args(); v=audit(a.sample,a.reuse,a.library)
    with a.out.open('x') as f:
        json.dump(v,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
