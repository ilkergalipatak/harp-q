"""Pre-inference sampling and ordering for the six-prompt, two-envelope dense comparison."""
from itertools import permutations
import numpy as np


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
