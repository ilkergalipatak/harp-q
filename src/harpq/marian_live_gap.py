"""Weight-free witness for the two-step W6 band deferral on the twelve ME1 sources."""
from .marian_band_cache import FILE,RAM,GPU


def tiers(bands,skips):
    order=[];out=[]
    for band,skip in zip(bands,skips,strict=True):
        if type(band)!=int or band not in range(8) or skip not in (0,1):
            raise ValueError("invalid band/omission")
        if skip:
            out.append(-1);continue
        distance=order.index(band) if band in order else 8
        out.append(GPU if distance<2 else RAM if distance<4 else FILE)
        if band in order:order.remove(band)
        order.insert(0,band)
    return out


def changed_layers(before,after):
    if len(before)!=6 or len(after)!=6:raise ValueError("all six decoder layers required")
    return [l for l in range(6) if before[l]!=after[l]]


def schedule(limit,repair):
    for t in range(limit):
        if repair and t==4:
            yield 2,True
            yield 3,True
        yield t,False
