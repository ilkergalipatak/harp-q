"""Exact tiny-slack storage frontier for independent whole-group low versions."""
from itertools import combinations


def flat_views(base_records, slack, views):
    if slack<0 or base_records<1 or len({i for i,_,_ in views})!=len(views):
        raise ValueError("bad slot inventory")
    if not views:return 0,0,[]
    if any(v<=0 or s<=0 for _,v,s in views): raise ValueError("expected positive costs and savings")
    index=lambda n:((64+64*n+4095)//4096)*4096
    bound=min(len(views),slack//min(v for _,v,_ in views))
    if bound>3: raise ValueError("only intended for proven tiny slack")
    best=(0,0,())
    for n in range(1,bound+1):
        di=index(base_records+n)-index(base_records)
        for choice in combinations(views,n):
            used=di+sum(v for _,v,_ in choice)
            if used<=slack:
                gain=5*sum(s for _,_,s in choice)-9*di
                rank=(gain,-used,tuple(-i for i,_,_ in choice))
                if rank>best:best=rank
    return best[0],-best[1],[-i for i in best[2]]
