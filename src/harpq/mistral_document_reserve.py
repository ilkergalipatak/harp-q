"""One natural English prefix per document; source-only, deterministic and outcome-blind."""
from collections import defaultdict
from hashlib import sha256


def roster(rows,previous,screen_size=64,min_reserve=48):
    def grams(ids):return {tuple(ids[i:i+12]) for i in range(len(ids)-11)}
    def key(salt,value):return (sha256(('harpq-mistral-wmt-v1:'+salt+':'+value).encode()).digest(),value)
    if min(screen_size,min_reserve)<1:raise ValueError('empty quota')
    used=set()
    for p in previous:
        if len(p)!=65:raise ValueError('unexpected prior history')
        used.update(grams(tuple(map(int,p))))
    groups=defaultdict(list);segments=set()
    for doc,seg,domain,ids in rows:
        if not doc or not seg or not domain or seg in segments:raise ValueError('ambiguous source identity')
        segments.add(seg)
        if len(ids)<65:continue
        tokens=tuple(ids[:65])
        if any(type(v)!=int or not 0<=v<32000 for v in tokens):raise ValueError('invalid Mistral ID')
        groups[doc].append((seg,domain,tokens))
    selected=[]
    for doc in sorted(groups,key=lambda v:key('doc',v)):
        for seg,domain,ids in sorted(groups[doc],key=lambda v:key('segment',v[0])):
            g=grams(ids)
            if g.isdisjoint(used):
                selected.append([doc,seg,domain,list(ids)]);used.update(g);break
    if len(selected)<screen_size+min_reserve:raise ValueError('insufficient clean documents; do not redraw')
    return dict(screen=selected[:screen_size],reserve=selected[screen_size:])
