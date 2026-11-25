"""Compare like-for-like prefill and decode counters; no accelerator dependency."""
from collections import Counter
from math import isfinite
from statistics import median


def verify_packets(serial, group, calls):
    for steps, widths in ((serial,[1,1,1,1]), (group,[4])):
        expected=[('prompt',w) for w in widths]+[('decode',1)]*3
        if [(s['phase'],s['rows']) for s in steps]!=expected:
            raise ValueError('wrong prompt/decode coverage')
        for s in steps:
            c=s['counts']
            if (s['calls']!=calls or c['chunks']!=c['requests'] or c.get('fallback_projections',0)
                    or any(type(v) is not int or v<0 for v in c.values())):
                raise ValueError('incomplete projection coverage or invalid nominal counts')
    if serial[0]['counts']!=group[0]['counts'] or serial[4:]!=group[1:]:
        raise ValueError('expected exactly one cold traversal and unchanged decode traffic')
    total=Counter()
    for s in serial[:4]: total.update(s['counts'])
    return dict(serial_prompt=dict(total),group_prompt=group[0]['counts'])


def timing_pairs(serial, group):
    if (len(serial)!=3 or len(group)!=3 or any(not isfinite(v) or v<=0 for v in [*serial,*group])):
        raise ValueError('expected three finite fresh-process pairs')
    ratios=[s/g for s,g in zip(serial,group,strict=True)]
    return dict(serial_s=serial,group_s=group,speedups=ratios,median_speedup=median(ratios),
                passed=all(g<=.8*s for s,g in zip(serial,group,strict=True)))
