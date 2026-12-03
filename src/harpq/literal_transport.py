"""Literal HQGT001 payloads for already-quantized, independently bought gate/up stages."""
from hashlib import sha256

SIZES=(2621440,1114112,983040)
INDEX=73728


def hybrid_extent(k,stage):
    """Canonical offset/charge of one G29 frame (group order within each stage)."""
    if type(k) is not int or not 0<=k<448 or type(stage) is not int or stage not in (0,1,2):
        raise ValueError("invalid Mistral split frame")
    pairs,within=divmod(k,28)
    odd=within>=14
    size=SIZES[stage]+4096
    if stage==1:
        odd_before=14*pairs+max(0,within-14)
        return k*size-odd_before*16384,size-(16384 if odd else 0)
    if stage==2 and odd:
        raise ValueError("no odd-layer tail")
    return (k if stage==0 else pairs*14+within)*size,size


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
