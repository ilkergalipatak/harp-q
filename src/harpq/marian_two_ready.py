"""Replay the *same* bounded LRU with two chronological schedules."""
from .marian_band_cache import BANDS,CAPS,CODE,FRAME_PAIR,LAYERS,sources,traffic

def replay_pair(a,b,cap):
    if cap not in ("narrow","wide") or any(type(v)!=bytes or not v or len(v)%LAYERS or max(v)>=BANDS for v in (a,b)):
        raise ValueError("unsupported Marian pair")
    g,h=CAPS[cap]
    serial=traffic(sources(a+b,g,h))
    lru=[[] for _ in range(LAYERS)];reads=copies=shared=0
    for i in range(max(len(a),len(b))):
        bands=[v[i] for v in (a,b) if i<len(v)]
        if len(bands)==2 and bands[0]==bands[1]:shared+=1;bands.pop()
        # An expert's counterpart here is one fc2 band at exactly this layer.
        row=lru[i%LAYERS]
        for band in bands:
            distance=row.index(band) if band in row else h
            reads+=int(distance==h);copies+=int(distance>=g)
            if distance<h:row.pop(distance)
            row.insert(0,band);del row[h:]
    return dict(serial=[serial["file"],serial["h2d"]],paired=[reads*FRAME_PAIR,copies*CODE],
                coactive=min(len(a),len(b)),solo=abs(len(a)-len(b)),shared=shared)
