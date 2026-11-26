"""Predeclared four-pair decision rule for the cold expert replays."""
from statistics import median


def paired_clock(serial,guard):
    if len(serial)!=4 or len(guard)!=4 or any(type(v) is not int or v<=0 for v in (*serial,*guard)):
        raise ValueError('four positive clock pairs required')
    return dict(serial_ns=serial,guard_ns=guard,serial_ms=median(serial)/1e6,guard_ms=median(guard)/1e6,
                improvements_pct=[100*(s-g)/s for s,g in zip(serial,guard,strict=True)],
                all_clear_five_percent=all(100*g<=95*s for s,g in zip(serial,guard,strict=True)))
