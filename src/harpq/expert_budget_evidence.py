"""Geometry witnesses and exhaustive small-block control, independent of greedy admission."""
from itertools import product


def stage_slots(rows,envelope):
    if type(rows) is not int or not 1<=rows<=8 or envelope not in ('tight','roomy'):
        raise ValueError('invalid bounded forward')
    return 2*rows+1 if envelope=='tight' else 4*rows


def exhaustive(ids,probs,capacity,policy):
    pairs=[(e,round(p*32768)**2) for row,ws in zip(ids,probs,strict=True) for e,p in zip(row,ws,strict=True)]
    active=sorted({e for e,_ in pairs});mass=[sum(v for j,v in pairs if j==e) for e in active]
    if not 0<len(active)<=8 or capacity<len(active) or policy not in ('gate','round-robin'):
        raise ValueError('invalid oracle input')
    spent=min(capacity,4*len(active))
    def score(choice):
        if policy=='round-robin':return -sum(n*n for n in choice),choice
        return sum(m*(0,4,6,7)[n-1] for m,n in zip(mass,choice,strict=True)),choice
    best=max((c for c in product(range(1,5),repeat=len(active)) if sum(c)==spent),key=score)
    return dict(zip(active,best,strict=True))


def check_projection(c,name,rows,prefix,layout):
    chunks=list(layout.chunks())
    physical=prefix*sum(x.physical_bytes for x in chunks)
    logical=prefix*sum(x.logical_bytes for x in chunks)
    count=prefix*len(chunks)
    expected=dict(name=name,rows=rows,effective=prefix,stop=0,discarded=0,chunks=count,gpu_hits=0,
                  ram_hits=0,ssd_physical=physical,ssd_logical=logical,weight_h2d=logical,activation_h2d=0,
                  activation_d2h=0)
    if any(c[k]!=v for k,v in expected.items()) or not 0<c['requests']<=count:
        raise ValueError(f'incorrect packet plan or weight transfer for {name}')
    return physical
