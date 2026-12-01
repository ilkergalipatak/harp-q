"""Two chronological passes; the statistical unit is a prompt, not a process or token."""
from statistics import mean
from .micro_teacher import SENTINELS

ARMS=('fixed-retain','dynamic-retain')


def schedule(qualified):
    cells=[(g,k,r) for r in SENTINELS for g,k in ((2,'wiki'),(4,'play'),(4,'wiki'),(2,'play'))]
    if not isinstance(qualified,list) or any(v not in list(map(list,cells)) for v in qualified):
        raise ValueError('unregistered or partial clock admission')
    eligible=set(map(tuple,qualified))
    if len(eligible)!=len(qualified):raise ValueError('duplicate admitted pair')
    first=[(g,k,r,a) for i,(g,k,r) in enumerate(cells) if (g,k,r) in eligible
           for a in (ARMS[::-1] if (i+i//4)%2 else ARMS)]
    return [(f'g{g}-c{j:02}-q{r:03}-{k}',g,k,r,a) for j,(g,k,r,a) in enumerate(first+first[::-1])]


def summarize(qualified,clocks):
    jobs=schedule(qualified)
    if set(clocks)!={t for t,*_ in jobs}:raise ValueError('missing clock or extra scope')
    groups={}
    for t,g,k,r,a in jobs:groups.setdefault((g,k,r,a),[]).append(clocks[t])
    out={}
    for g in (2,4):
        for k in ('wiki','play'):
            rows={}
            for r in SENTINELS:
                if [g,k,r] not in qualified:continue
                arms=rows[str(r)]={}
                for arm in ARMS:
                    first,second=groups[g,k,r,arm]
                    if first['tokens']!=second['tokens']:raise ValueError('repeated clock changed emissions')
                    n=len(first['tokens'])
                    if not 1<=n<=4 or any(len(x['decode_ns'])!=n-1 for x in (first,second)):
                        raise ValueError('missing observed decode interval')
                    arms[arm]=dict(emissions=n,ttft=mean(x['ttft_ns'] for x in (first,second))/1e6,
                        completion=mean(x['completion_ns'] for x in (first,second))/1e6,
                        decode=mean(mean(x['decode_ns']) for x in (first,second))/1e6 if n>1 else None)
            cell=out[f'{g}-{k}']=dict(qualified=list(map(int,rows)),rows=rows)
            for metric in ('ttft','completion','decode'):
                pairs=[(a[ARMS[0]][metric],a[ARMS[1]][metric]) for a in rows.values()
                       if all(a[arm][metric] is not None for arm in ARMS)]
                cell[metric]=None
                if pairs:
                    f,d=map(mean,zip(*pairs,strict=True))
                    cell[metric]=dict(fixed_ms=f,dynamic_ms=d,fixed_pct=100*(f/d-1),
                                      fixed_wins=sum(x<y for x,y in pairs),compared=len(pairs))
    return out
