"""Independent grammar for the physical device stream, without relying on host return stamps."""
def join_device(events, hit, *, layers=32, groups=14):
    sizes=(2621440,1114112,983040)
    actual=sorted(((s,e,'expand' if k=='expand' else n) for s,e,n,k in events
                   if k=='expand' or k=='h2d' and n in sizes), key=lambda z:z[:2])
    plan=[]
    for l in range(layers):
        late=not l%2 and not hit
        for i in range(groups):
            r=8*(l*groups+i);plan.extend(((r,0),(r,1)))
            if late and i:plan.extend(((r-8,2),(r-8,3)))
            if not late:plan.append((r,3))
        if late:plan.extend(((r,2),(r,3)))
    if len(actual)!=len(plan):raise ValueError('incomplete physical wave')
    ends=0;out={}
    for (r,k),(a,b,label) in zip(plan,actual,strict=True):
        if not ends<=a<b or label!=(*sizes,'expand')[k]:raise ValueError('wrong physical wave order')
        ends=b;out[r,k]=(a,b)
    return out
