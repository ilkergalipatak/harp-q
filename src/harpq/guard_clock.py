"""Predeclared four-pair decision rule for the cold expert replays."""
from statistics import median


def paired_clock(serial,guard):
    if len(serial)!=4 or len(guard)!=4 or any(type(v) is not int or v<=0 for v in (*serial,*guard)):
        raise ValueError('four positive clock pairs required')
    return dict(serial_ns=serial,guard_ns=guard,serial_ms=median(serial)/1e6,guard_ms=median(guard)/1e6,
                improvements_pct=[100*(s-g)/s for s,g in zip(serial,guard,strict=True)],
                all_clear_five_percent=all(100*g<=95*s for s,g in zip(serial,guard,strict=True)))


def expert_open_clock(eager,demand):
    """Two charged opens plus a separate, all-GPU-hit negative control."""
    for arm in (eager,demand):
        if len(arm)!=4 or any(len(row)!=3 or any(type(t) is not int or t<=0 for t in row) for row in arm):
            raise ValueError('four matched workers of three positive timings required')
    def compare(fn):
        r=paired_clock([fn(v) for v in eager],[fn(v) for v in demand])
        return {k.replace('serial','eager').replace('guard','demand'):v for k,v in r.items()}
    return {k:compare(fn) for k,fn in [('opening_pair',lambda v:v[0]+v[1]),
                ('two_new',lambda v:v[0]),('one_new',lambda v:v[1]),('hot',lambda v:v[2])]}
