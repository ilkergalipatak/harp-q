"""Emit fresh authenticated MC1 files, never overwrite the HQRA pack."""
from contextlib import ExitStack
from hashlib import sha256
import numpy as np
from .anchor_packets import frame,read_matrix
from .mistral_cells import encode,decode


def wire_name(name):
    return 'MC1-'+name


def projection_scope(role):
    if role not in ('up','down'):raise ValueError('one registered projection family required')
    return {f'model.layers.{i}.mlp.{role}_proj' for i in range(32)},([14336,4096] if role=='up' else [4096,14336])


def down_levels(actual):
    values=[actual.get(f'model.layers.{i}.mlp.down_proj') for i in range(32)]
    if values!=[4 if i in (1,24,29,30) else 3 for i in range(32)]:raise ValueError('down depth plan differs')
    return values


def pack_matrix(name,source,meta,load_stripe,dest,crc):
    rows,cols=meta['shape'];wire=wire_name(name)
    hashes=[sha256() for _ in range(4)]
    with ExitStack() as stack:
        outs=[stack.enter_context((dest/f'{wire}.{j}').open('xb')) for j in range(4)]
        for row,old,_ in read_matrix(source,name,meta,4,crc):
            if len(old)!=4:raise ValueError('missing original stage')
            w=load_stripe(row);parts=encode(w)
            if w.shape!=(128,cols) or parts[:2]!=old[:2]:raise ValueError('original anchor mismatch')
            parent=bytes(32)
            for i,body in enumerate(parts):
                if not np.isfinite(decode(parts[:i+1],cols)).all():raise ValueError('nonfinite prefix')
                blob=frame(wire,row,cols,i,parent,body,crc)
                outs[i].write(blob);hashes[i].update(blob);parent=sha256(blob).digest()
        sizes=[f.tell() for f in outs]
    if sizes!=meta['size']:raise ValueError('unequal aligned stage budget')
    return dict(shape=[rows,cols],size=sizes,sha=[h.hexdigest() for h in hashes])
