"""Train a static lazy residency directory; timings and model outputs are not simulated."""
import numpy as np
from .granite_prompt_slots import _routes,_tiers
from .granite_retained_suffix import _prefix,layout_steps


def knapsack(items,cap):
    """One option per expert; capacity units and rewards are exact integers."""
    values=np.zeros(cap+1,dtype='i8')
    choices=np.zeros((len(items),cap+1),dtype='u1')
    for i,options in enumerate(items):
        if options[0]!=(0,0):raise ValueError('missing bypass')
        nxt=values.copy()
        for j,(cost,gain) in enumerate(options[1:],1):
            if cost<=0 or gain<0:raise ValueError('invalid option')
            if cost>cap:continue
            possible=values[:-cost]+gain;win=possible>nxt[cost:]
            np.copyto(nxt[cost:],possible,where=win);choices[i,cost:][win]=j
        values=nxt
    result=int(values[cap]);selected=[]
    for i in range(len(items)-1,-1,-1):
        j=int(choices[i,cap]);selected.append(j);cap-=items[i][j][0]
    return selected[::-1],result


def hit_counts(trace):
    p=np.zeros((24,32),dtype='i8');s=p.copy()
    def hist(a):
        ids=a+32*np.arange(24)[None,:,None]
        return np.bincount(ids.ravel(),minlength=24*32).reshape(24,32)
    for r in trace:
        r=_routes(r,64)
        for total,a in ((p,r),(s,r[:,:,:2])):
            warm,scored=hist(a[:16]),hist(a[16:])
            total+=scored-((warm==0)&(scored>0))
    return p,s


def fit(p,s,order,width,allow_tails):
    dest=_tiers(order,width).copy();dest[dest==2]=0
    if (p.shape!=dest.shape or s.shape!=p.shape or (p<0).any() or (s<0).any()
            or (p<s).any()):raise ValueError('invalid reuse counts')
    f6,h6=map(int,_prefix(3));ft=int(_prefix(4)[0])-f6
    pc=h6//4096;tc=(ft+8192)//4096;cap=24*2*width*pc
    if h6%4096 or ft%4096:raise ValueError('unaligned price')
    items=[]
    for gpu,pv,sv in zip(dest.flat,p.flat,s.flat,strict=True):
        prefix=int(pv)*f6;tail=int(sv)*ft
        opts=[(0,0)]
        if gpu:
            if allow_tails:opts.append((tc,tail))
        else:
            opts.append((pc,prefix))
            if allow_tails:opts.append((pc+tc,prefix+tail))
        items.append(opts)
    sel,gain=knapsack(items,cap);tails=np.zeros_like(dest,dtype=bool);used=0
    for i,j in enumerate(sel):
        if j:
            if dest.flat[i]:tails.flat[i]=True
            else:dest.flat[i]=2;tails.flat[i]=(j==2)
            used+=items[i][j][0]*4096
    return dest,tails,gain,used


def optimal_file(routes,order,width):
    """Hindsight bound with cold demand and one common, immutable directory."""
    p,s=hit_counts(routes);dest,tails,gain,_=fit(p,s,order,width,True)
    f6=int(_prefix(3)[0]);ft=int(_prefix(4)[0])-f6
    results=[int(layout_steps(x,dest,tails)[16:,1].sum()) for x in routes]
    cold=len(routes)*48*24*(8*f6+2*ft)
    if cold-sum(results)!=int(p[dest==1].sum())*f6+gain:
        raise ValueError('chronological optimum differs from additive rewards')
    return results
