"""Literal HQGT001 payloads for already-quantized, independently bought gate/up stages."""
from hashlib import sha256

SIZES=(2621440,1114112,983040)
INDEX=73728


def geometry():
    def total(counts):
        return INDEX+sum(n*(size+4096) for n,size in zip(counts,SIZES,strict=True))
    return total((448,448,224)),total((448,357,84))


def literal_group(k, groups, sizes, pins, read, frame):
    if k<0 or groups<1 or len(sizes)!=3:
        raise ValueError("invalid gate geometry")
    dep=bytes(32)
    for s in range(2 if k//groups%2 else 3):
        raw=read(k,s)
        if len(raw)!=sizes[s] or sha256(raw).hexdigest()!=pins[s]:
            raise ValueError("source is not the sealed packed quantized stage")
        wire=frame(k,s,raw,b"\0"+raw,dep)
        dep=sha256(wire).digest()
        yield s,wire
