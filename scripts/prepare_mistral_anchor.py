"""Write authenticated, separate stage files; never serialize shared original tensors."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from harpq.anchor_packets import encode_stripe, decode_stripe, frame
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS,names
from harpq.model_pilot import rtn4


def prepare(a):
    crc=native_checksum(a.library)
    projections,shared=names(True)
    a.out.mkdir(mode=0o700)
    index={}
    with ExitStack() as stack:
        tensors={}
        for filename,(size,digest) in SHARDS.items():
            p=a.model/filename
            if p.stat().st_size!=size or sha256_file(p)!=digest: raise ValueError(filename)
            shard=stack.enter_context(safe_open(p,framework='pt',device='cpu'))
            for k in shard.keys():
                if k in tensors: raise ValueError(k)
                tensors[k]=shard
        if set(tensors)!=shared|{n+'.weight' for n in projections}: raise ValueError('inventory')
        for n in sorted(projections):
            k=n+'.weight'; weight=tensors[k].get_tensor(k); rows,cols=weight.shape
            paths=[a.out/f'{n}.{i}' for i in range(4)]
            hashes=[sha256() for _ in paths]
            ref=sha256()
            if rows%128 or cols%128: raise ValueError('unaligned matrix')
            with ExitStack() as streams:
                outs=[streams.enter_context(p.open('xb')) for p in paths]
                for r in range(0,rows,128):
                    w=weight[r:r+128].float().numpy()
                    bodies=encode_stripe(w)
                    truth=rtn4(w,128)[0]
                    if not np.array_equal(decode_stripe(bodies[:2],cols),truth):
                        raise ValueError('static W4 changed')
                    # Canonical positive zero for cross-device float byte identity.
                    truth[truth==0]=0
                    ref.update(truth.tobytes())
                    parent=bytes(32)
                    for i,body in enumerate(bodies):
                        blob=frame(n,r,cols,i,parent,body,crc)
                        outs[i].write(blob);hashes[i].update(blob);parent=sha256(blob).digest()
            index[n]=dict(shape=[rows,cols],size=[p.stat().st_size for p in paths],
                          sha=[h.hexdigest() for h in hashes],static_rtn_float32=ref.hexdigest())
            if len(index)%7==0: print('packed',len(index),'/224',flush=True)
    manifest=a.out/'manifest.json'
    with manifest.open('x') as f:
        json.dump(dict(format='HQRA0001',shards=SHARDS,matrices=index),f,sort_keys=True,separators=(',',':'))
    print('sealed',sha256_file(manifest),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','library','out'): p.add_argument(k,type=Path)
    prepare(p.parse_args())
