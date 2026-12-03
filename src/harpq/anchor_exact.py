"""Preflight admission of an authenticated two-file aligned target, with no RAM credit."""
import re


def check_entries(rows,index_bytes,cap):
    if len(rows)!=64 or index_bytes!=12288:raise ValueError('bad catalog extent')
    end=[0,0]
    for pair in rows:
        if len(pair)!=2:raise ValueError('missing stage')
        for i,(off,n,digest) in enumerate(pair):
            if (type(off)!=int or off!=end[i] or type(n)!=int or not 0<n<=512<<10 or n%4096 or
                    not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest)):
                raise ValueError('bad extent')
            end[i]+=n
    if index_bytes+sum(end)>cap:raise ValueError('exact cold request exceeds budget')
    return tuple(end)
