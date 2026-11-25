"""Frozen two-prompt comparison: match output counts without forcing token identity."""
from statistics import median

from .memory_envelope import sustained_stop

MEASURED='521bdb2ab382b3ed8cccd7fb7f27a1dba1471985cbc6abdcfe95963667583c51'
DRIVER='cef429d222b2e2ab75e6f35caee3cddf32d13cbb6252dbffd447ba2a54cc9b31'


def cases():
    return [(r,k,s) for r in (7,31) for k,s in [('q4','A'),('q6','A'),('q6','B'),('q4','B')]]


def name(row,arm,rep):
    if (row,arm,rep) not in cases():raise ValueError('not a frozen comparison case')
    return f'cross32-{row}-{arm}-{rep}'


def horizons(rows):
    if len(rows)<2:raise ValueError('need at least two arms')
    length=min(len(v['tokens']) for v in rows.values())
    out={}
    for k,v in rows.items():
        tokens=v['tokens'];stop=sustained_stop(tokens);first=v['launch_to_token_ns'];dt=v['decode_ns']
        if len(tokens)!=1+len(dt) or any(type(t) is not int or t<=0 for t in [first,*dt]):
            raise ValueError('missing or nonpositive token duration')
        out[k]=dict(count=len(tokens),stop=stop,first_ns=first,matched_ns=first+sum(dt[:length-1]),
                    finish_ns=first+sum(dt),median_decode_ns=median(dt) if dt else None)
    return dict(length=length,arms=out)
