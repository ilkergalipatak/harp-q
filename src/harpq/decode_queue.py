"""Registered block-level, paired comparison; tokens within a history aren't replicates."""
from math import isfinite

ORDERS=(('serial','queue','full'),('queue','full','serial'),('full','serial','queue'))


def decision(blocks):
    if len(blocks)!=len(ORDERS):raise ValueError('need three full blocks')
    out={}
    for control in ('serial','full'):
        pairs=[]
        for b,order in zip(blocks,ORDERS,strict=True):
            if set(b)!=set(order):raise ValueError('incomplete block')
            row={}
            for metric in ('mean','p95'):
                a,c=b['queue'][metric],b[control][metric]
                if not all(isfinite(v) and v>0 for v in (a,c)):raise ValueError('invalid wall times')
                row[metric]=100*(a/c-1)
            pairs.append(row)
        out[control]=pairs
    return dict(vs=out,advance=all(v<=-5 for row in out['serial'] for v in row.values()),
                beats_full=all(v<0 for row in out['full'] for v in row.values()))
