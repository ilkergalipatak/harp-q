"""Pre-inference sampling and ordering for the six-prompt, two-envelope dense comparison."""
from itertools import permutations
import numpy as np

PROTOCOL='ea887e753c5171d3854d898109d706f1ad0e4e8667208f7e6c404e5b3cd5dbde'
PROMPTS='5a3be365aa7d3f8eb82ec51b2633c3231b1587a3538416dc4dfe477e8171bd4a'


def _matches(corpus, prompt):
    n=len(prompt)
    if len(corpus)<n:return 0
    starts=np.flatnonzero((corpus[:len(corpus)-n+1]==prompt[0]) & (corpus[n-1:]==prompt[-1]))
    return sum(np.array_equal(corpus[i:i+n],prompt) for i in starts)


def select(test,train,validation,excluded):
    for corpus in (test,train,validation):
        if corpus.ndim!=1 or corpus.dtype.kind not in 'iu' or len(corpus)<16:
            raise ValueError('missing token stream')
    if any(not 0<=s<e<=len(test) for s,e in excluded):raise ValueError('invalid excluded interval')
    blocked=list(excluded);chosen=[]
    for i in range(6):
        lo=i*len(test)//6;hi=(i+1)*len(test)//6;center=(lo+hi)//2-24
        positions=np.arange(lo,hi-48+1)
        for s,e in blocked:positions=positions[(positions+48+64<=s)|(e+64<=positions)]
        for j in positions[np.argsort(abs(positions-center),kind='stable')]:
            p=test[j:j+16]
            if _matches(test,p)==1 and not _matches(train,p) and not _matches(validation,p):
                s=int(j);chosen.append(s);blocked.append((s,s+48));break
        else:raise ValueError('no unexposed prompt in stratum')
    return chosen,np.stack([test[s:s+48] for s in chosen]).astype('<i8')


def schedule():
    orders=list(permutations(('serial','verify','q4')))
    return [(i,h,k) for i in range(6) for h in ((2,4) if i%2==0 else (4,2))
            for k in (orders[i] if h==2 else orders[i][::-1])]


def prompt_at(ids,row):
    if (type(row) is not int or not 0<=row<6 or ids.shape!=(6,16) or ids.dtype!=np.dtype('<i8')
            or ids.min()<0 or ids.max()>=32000):raise ValueError('expected six sealed prompts, no targets')
    return ids[row].tolist()


def run_name(i,h,k):
    if (i,h,k) not in schedule():raise ValueError('not a registered trial')
    return f'blind6-r{i}-h{h}-{k}'


def summarize(rows):
    from .cross_engine import horizons
    if set(rows)!=set(map(str,range(6))):raise ValueError('all six registered rows required')
    failed=[i for i,r in rows.items() if 'failure' in r]
    if failed:return dict(history_gate=False,failed=failed,matched_ns=None,completion_ns=None)
    lanes=('serial','verify','q4')
    times={i:horizons({k:r[k] for k in lanes}) for i,r in rows.items()}
    def total(field):return {k:sum(x['arms'][k][field] for x in times.values()) for k in lanes}
    complete=total('finish_ns')
    worst=all(x['arms']['verify']['finish_ns']*100<=x['arms']['serial']['finish_ns']*105 for x in times.values())
    equal=all(r['equal'] is True for r in rows.values())
    aggregate=100*complete['verify']<=92*complete['serial']
    return dict(history_gate=aggregate and equal and worst,aggregate=aggregate,worst=worst,equal=equal,
                matched_ns=total('matched_ns'),completion_ns=complete,horizons=times)


def teacher_sequences(prompts,targets):
    if (targets.shape!=(6,32) or targets.dtype!=np.dtype('<i8') or targets.min()<0 or targets.max()>=32000):
        raise ValueError('expected all six corpus continuations')
    prompt_at(prompts,0)
    return np.concatenate((prompts,targets[:,:-1]),axis=1)


def quality_decision(timing,harp_nll,q4_nll):
    times=timing['matched_ns']
    if times is None:return None
    if not all(np.isfinite(x) and x>=0 for x in (harp_nll,q4_nll)):raise ValueError('invalid corpus loss')
    return {k:bool(times[k]<times['q4'] and harp_nll<q4_nll and (k=='serial' or timing['equal']))
            for k in ('serial','verify')}
