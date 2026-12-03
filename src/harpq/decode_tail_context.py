"""Describe a frozen pooled decode p95, keeping each two-request process block intact."""
from math import isfinite


def compare(candidate,reference):
    rows=set(range(40,48))
    def unpack(v):
        if set(v)!=rows or any(len(xs)!=8 or any(not isfinite(x) or x<=0 for x in xs) for xs in v.values()):
            raise ValueError('expected all 64 identified positive clocks')
        return [(ms,row,j) for row,xs in v.items() for j,ms in enumerate(xs,1)]
    def p95(values):
        values=sorted(values);i,f=divmod((len(values)-1)*95,100)
        a,b=values[i],values[i+1]
        return dict(ms=a[0]+f/100*(b[0]-a[0]),support=[(j+1,v[1],v[2],v[0]) for j,v in ((i,a),(i+1,b))])
    a,b=unpack(candidate),unpack(reference);ap,bp=p95(a),p95(b);omits=[]
    for block in range(4):
        def keep(v):return [x for x in v if (x[1]-40)//2!=block]
        omits.append(p95(keep(a))['ms']-p95(keep(b))['ms'])
    return dict(candidate=ap,reference=bp,delta_ms=ap['ms']-bp['ms'],omitted_ms=omits)
