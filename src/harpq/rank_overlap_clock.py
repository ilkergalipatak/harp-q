"""Measured receipt shape for a single-slot decode rank handoff."""
from math import isfinite
from .rank_budget import FREE

ORDER=(('queue','early','full'),('early','full','queue'),('full','queue','early'))

def validate_mode(enabled,arms,projection_clock):
    if enabled and (not arms or projection_clock or
                    not set(arms)<={'decode-queue','dev-ordinary','dev-learned',FREE}):
        raise ValueError('early rank requires the unprofiled selected width-one queue')

def decision(blocks):
    if len(blocks)!=3:raise ValueError('three complete orders required')
    vs={'queue':[],'full':[]}
    for b in blocks:
        if set(b)!=set(ORDER[0]):raise ValueError('three arms required')
        for arm in vs:
            values={}
            for metric in ('mean','p95'):
                e,c=b['early'][metric],b[arm][metric]
                if not all(isfinite(v) and v>0 for v in (c,e)):raise ValueError('invalid clock')
                values[metric]=100*(e/c-1)
            vs[arm].append(values)
    return dict(vs=vs,advance=all(pair[m]<=-5 for pair in vs['queue'] for m in ('mean','p95')))

def tickets(rows,begin,end):
    if len(rows)!=32:raise ValueError('one ticket for every down projection')
    ready=base=join=0;prev=begin
    for i,(layer,start,issued,returned,was_ready,completed) in enumerate(rows):
        if (layer!=i or type(was_ready)!=bool or any(type(v)!=int for v in (start,issued,returned,completed))
                or not prev<=start<=issued<=returned<=completed<=end):raise ValueError('invalid rank handoff')
        ready+=was_ready;base+=returned-issued;join+=completed-returned;prev=completed
    return ready,base,join
