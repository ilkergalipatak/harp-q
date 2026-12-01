"""Registered Marian TTFT/ITL endpoints on identical completed translations."""
from .marian_cache_clock import policy_cost


def schedule(period,n):
    if type(period)!=int or period not in range(4) or n<2:raise ValueError('invalid period or panel')
    return ('resident','stream','stream','resident')[period],[0,1,*(
        range(n) if period<2 else reversed(range(n)))]


def intervals(begin,emissions,n):
    if type(begin)!=int or begin<=0 or len(emissions)!=n or not n:
        raise ValueError('incomplete sentence interval')
    delta=[b-a for a,b in zip([begin,*emissions[:-1]],emissions)]
    if any(type(t)!=int for t in emissions) or min(delta)<=0:raise ValueError('invalid emission time')
    return emissions[-1]-begin,delta[0],delta[1:]


def check_visit(row,gold,flow,ident,previous,end):
    if (row['id']!=ident or any(row[k]!=gold[k] for k in
            ('ids','capped','bands','sources','ranges_sha','file_h2d'))
            or row['blocks']!=flow['encode'] or row['target_reads']!=flow['decode'] or row['target_reads']
            or row['guest']<row['file_h2d'][0]+sum(f for _,f,_ in row['blocks'])):
        raise ValueError('scored or warm-up work differs from the qualified run')
    metrics=intervals(row['begin'],row['emissions'],len(row['ids']))
    if not previous<=row['begin']<row['emissions'][-1]<=end:raise ValueError('overlapping/clipped clocks')
    return metrics


def endpoints(resident,stream,docs):
    out={}
    for name,k in [('sentence',0),('ttft',1),('continuation',2)]:
        def convert(arm):
            return [[(r[k] if k!=2 else r[0],r[1],r[2]) for r in run] for run in arm]
        v=policy_cost(convert(resident),convert(stream),docs,teacher=k==2)
        v['resident']=v.pop('folded');v['stream']=v.pop('wide');out[name]=v
    return out
