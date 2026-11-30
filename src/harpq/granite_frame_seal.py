"""Certify HQRG3201 frames against the original stage hashes and decoder semantics."""
from hashlib import sha256
from .granite_rtn_wire import frame_size,unframe


def check_active(log):
    if ([line for line in log if line.startswith('GNCERT')]!=['GNCERT HQGF0001 1572904']
            or any(line.startswith('GNPHASE') for line in log)):
        raise ValueError('expected one enrolled frame table and no diagnostic phase timer')


def certify(name,cols,stage,image,pin,parents,checksum):
    width=frame_size(cols,stage)
    if len(parents)!=8 or len(image)!=8*width or sha256(image).hexdigest()!=pin:
        raise ValueError('unsealed or incomplete stage')
    out=[]
    for j,parent in enumerate(parents):
        raw=image[j*width:(j+1)*width]
        unframe(raw,name,j*128,cols,stage,parent,checksum)
        out.append(sha256(raw).digest())
    return out
