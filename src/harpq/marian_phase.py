"""Frozen Marian teacher views and validation of synchronized diagnostic intervals."""
from .marian_band_cache import FILE, RAM, GPU

PHASES=('select','base','codes','unpack_scale','residual')
NESTED=('read_verify','stage_host','upload')


def phase_view(rows,i):
    if len(rows)!=256 or type(i)!=int or i not in range(4):raise ValueError('invalid Marian phase panel')
    measured=rows[8::16]
    return rows[:2],measured[::-1] if i>=2 else measured,i in (1,2)


def account(call,tiers,rows):
    """Six physically ordered fc2 invocations in a single actual decoder call."""
    lo,hi=call
    if len(rows)!=6 or len(tiers)!=6 or not 0<lo<hi:raise ValueError('invalid six-layer call')
    outer=[0]*5;inner=[0]*3
    for s,row in zip(tiers,rows,strict=True):
        if s not in (FILE,RAM,GPU) or len(row)!=9 or not all(type(v)==int for v in row):
            raise ValueError('invalid phase record')
        times=row[:6];spans=[b-a for a,b in zip(times,times[1:])];nested=row[6:]
        if (not lo<=times[0]<times[-1]<=hi or min(spans)<=0 or min(nested)<0 or sum(nested)>spans[2]
                or [x>0 for x in nested]!=[s==FILE,s==FILE,s!=GPU]):
            raise ValueError('overlap, uncharged or impossible source duration')
        lo=times[-1]
        outer=[a+b for a,b in zip(outer,spans)];inner=[a+b for a,b in zip(inner,nested)]
    return outer,inner


def target(regions,fenced,ordinary):
    """Only name a shared, unique leader. Do not extrapolate a badly perturbed clock."""
    if not len(regions)==len(fenced)==len(ordinary)==2:raise ValueError('two matched orders required')
    winners=[];whole=True
    for row,f,c in zip(regions,fenced,ordinary,strict=True):
        if len(row)!=5 or min(row)<=0 or not 0<sum(row)<=f or c<=0:raise ValueError('invalid phase totals')
        greatest=max(row)
        winners.append(PHASES[row.index(greatest)] if row.count(greatest)==1 and greatest>=.3*sum(row) else None)
        whole=whole and .75<=f/c<=1.25 and sum(row)>=.25*f
    winner=winners[0] if winners[0]==winners[1] else None
    return winner,bool(winner and whole)
