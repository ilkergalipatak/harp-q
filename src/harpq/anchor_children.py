"""Optional unequal-price children only, after all mandatory parents and catalog are paid."""
import numpy as np


def select(losses,costs,base,cap):
    a=np.asarray(losses,dtype=np.float64)
    if (not costs or a.shape!=(len(costs),2,2) or not np.isfinite(a).all() or np.any(a<0) or
            any(type(v)!=int or v<=0 or v%4096 for c in costs for v in c) or
            any(len(c)!=2 for c in costs) or type(base)!=int or base<0 or base%4096 or
            type(cap)!=int or cap<base):
        raise ValueError('invalid losses, mandatory charge or child prices')
    size=min((cap-base)//4096,sum(l+r for l,r in costs)//4096)+1
    tail=np.full(size,np.inf);tail[0]=0
    codes=np.zeros((len(costs),size),'u1')
    for i in reversed(range(len(costs))):
        best=tail+a[i,0,0]
        for l,r in ((0,1),(1,0),(1,1)):
            k=(costs[i][0]*l+costs[i][1]*r)//4096
            if k>=size:continue
            v=tail[:-k]+a[i,l,r];win=v<best[k:]
            best[k:][win]=v[win];codes[i,k:][win]=2*l+r
        tail=best
    cost=left=int(np.argmin(tail));out=[]
    for i,(p,q) in enumerate(costs):
        l,r=divmod(int(codes[i,left]),2);out.append((l,r));left-=(p*l+q*r)//4096
    if left:raise ArithmeticError('invalid reconstructed price')
    return float(tail[cost]),base+cost*4096,tuple(out)
